import argparse
import os
import random

from torch.utils.data import DataLoader
import numpy as np
from sklearn.cluster import KMeans
import torch
from torch.optim import SGD, lr_scheduler
from project_utils.cluster_utils import mixed_eval, AverageMeter
import vision_transformer as vits

from project_utils.general_utils import init_experiment, get_mean_lr, str2bool, get_dino_head_weights

from data.augmentations import get_transform
from data.get_datasets import get_datasets, get_class_splits
from data.get_datasets import get_val_datasets, get_class_splits

from tqdm import tqdm

import torch.nn as nn
import scipy.stats as stats
from project_utils.cluster_and_log_utils import log_accs_from_preds
from config import exp_root, dino_pretrain_path

from project_utils.AGE import AGE

class SupConLoss(torch.nn.Module):
    """Supervised Contrastive Learning: https://arxiv.org/pdf/2004.11362.pdf.
    It also supports the unsupervised contrastive loss in SimCLR
    From: https://github.com/HobbitLong/SupContrast"""

    def __init__(self, temperature=0.07, contrast_mode='all',
                 base_temperature=0.07):
        super(SupConLoss, self).__init__()
        self.temperature = temperature
        self.contrast_mode = contrast_mode
        self.base_temperature = base_temperature

    def forward(self, features, labels=None, mask=None):
        """Compute loss for model. If both `labels` and `mask` are None,
        it degenerates to SimCLR unsupervised loss:
        https://arxiv.org/pdf/2002.05709.pdf
        Args:
            features: hidden vector of shape [bsz, n_views, ...].
            labels: ground truth of shape [bsz].
            mask: contrastive mask of shape [bsz, bsz], mask_{i,j}=1 if sample j
                has the same class as sample i. Can be asymmetric.
        Returns:
            A loss scalar.
        """

        device = (torch.device('cuda')
                  if features.is_cuda
                  else torch.device('cpu'))

        if len(features.shape) < 3:
            raise ValueError('`features` needs to be [bsz, n_views, ...],'
                             'at least 3 dimensions are required')
        if len(features.shape) > 3:
            features = features.view(features.shape[0], features.shape[1], -1)

        batch_size = features.shape[0]
        if labels is not None and mask is not None:
            raise ValueError('Cannot define both `labels` and `mask`')
        elif labels is None and mask is None:
            mask = torch.eye(batch_size, dtype=torch.float32).to(device)
        elif labels is not None:
            labels = labels.contiguous().view(-1, 1)
            if labels.shape[0] != batch_size:
                raise ValueError('Num of labels does not match num of features')
            mask = torch.eq(labels, labels.T).float().to(device)
        else:
            mask = mask.float().to(device)

        contrast_count = features.shape[1]
        contrast_feature = torch.cat(torch.unbind(features, dim=1), dim=0)
        if self.contrast_mode == 'one':
            anchor_feature = features[:, 0]
            anchor_count = 1
        elif self.contrast_mode == 'all':
            anchor_feature = contrast_feature
            anchor_count = contrast_count
        else:
            raise ValueError('Unknown mode: {}'.format(self.contrast_mode))

        # compute logits
        anchor_dot_contrast = torch.div(
            torch.matmul(anchor_feature, contrast_feature.T),
            self.temperature)

        # for numerical stability
        logits_max, _ = torch.max(anchor_dot_contrast, dim=1, keepdim=True)
        logits = anchor_dot_contrast - logits_max.detach()

        # tile mask
        mask = mask.repeat(anchor_count, contrast_count)
        # mask-out self-contrast cases
        logits_mask = torch.scatter(
            torch.ones_like(mask),
            1,
            torch.arange(batch_size * anchor_count).view(-1, 1).to(device),
            0
        )
        mask = mask * logits_mask

        # compute log_prob
        exp_logits = torch.exp(logits) * logits_mask
        log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True))

        # compute mean of log-likelihood over positive
        mean_log_prob_pos = (mask * log_prob).sum(1) / mask.sum(1)

        # loss
        loss = - (self.temperature / self.base_temperature) * mean_log_prob_pos
        loss = loss.view(anchor_count, batch_size).mean()

        return loss

def compute_threshold(targets, conf):
    from collections import defaultdict
    class_stats = defaultdict(list)
    for t, c in zip(targets, conf):
        class_stats[int(t)].append(c)

    class_thresholds = {}
    for cls, values in class_stats.items():
        vals = np.array(values)
        mu = vals.mean()
        sigma = 0.8 * vals.std(ddof=1) if len(vals) > 1 else 0.0
        class_thresholds[cls] = mu - sigma

    global_threshold = np.mean(list(class_thresholds.values()))
    lambda_ = 0.5

    max_class = max(class_thresholds.keys())
    threshold_list = [
        lambda_ * class_thresholds[c] + (1 - lambda_) * global_threshold
        if c in class_thresholds else global_threshold
        for c in range(max_class + 1)
    ]

    return threshold_list

def extract_label(model, val_loader, args):
    model.eval()
    projection_head.eval()

    targets = np.array([])
    conf = np.array([])
    all_feats = []
    print('Collating features for threshold...')
    # First extract all features
    for batch_idx, (images, label, _) in enumerate(tqdm(val_loader)):
        images = images.cuda()

        # Pass features through base model and then additional learnable transform (linear layer)
        feats = model(images)
        feat, x_cls = projection_head(feats)
        x_cls = nn.Softmax(dim=1)(x_cls)
        feats = torch.nn.functional.normalize(feats, dim=-1)
        all_feats.append(feats[:, :].detach().cpu().numpy())
        conf = np.append(conf, x_cls.max(-1)[0].detach().cpu().numpy())
        targets = np.append(targets, label.cpu().numpy())

    all_feats = np.concatenate(all_feats)
    class_mean = []
    threshold_ = compute_threshold(targets, conf)
    for i in range(len(args.train_classes)):
        class_mean.append(np.mean(all_feats[targets == [i]], 0, keepdims=True))
    class_mean = np.concatenate(class_mean, axis=0)
    return threshold_, class_mean, all_feats, targets


class ContrastiveLearningViewGenerator(object):
    """Take two random crops of one image as the query and key."""

    def __init__(self, base_transform, n_views=2):
        self.base_transform = base_transform
        self.n_views = n_views

    def __call__(self, x):
        return [self.base_transform(x) for i in range(self.n_views)]


def train(projection_head, model, train_loader, test_loader, unlabelled_train_loader, val_loader, args):
    optimizer = SGD(list(projection_head.parameters()), lr=args.lr, momentum=args.momentum,
                    weight_decay=args.weight_decay)

    exp_lr_scheduler = lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.epochs,
        eta_min=args.lr * 1e-3,
    )
    optimizer_w = SGD(list(model.parameters()), lr=args.lr*5, momentum=args.momentum,
                    weight_decay=args.weight_decay)

    exp_lr_scheduler_w = lr_scheduler.CosineAnnealingLR(
        optimizer_w,
        T_max=args.epochs,
        eta_min=args.lr * 1e-3,
    )
    criterion = torch.nn.CrossEntropyLoss()

    for epoch in range(args.epochs):
        loss_record = AverageMeter()
        train_acc_record = AverageMeter()

        projection_head.train()
        model.train()
        tbar = tqdm(train_loader)
        for batch_idx, batch in enumerate(tbar):
            images, class_labels, uq_idxs = batch
            # hash_label = hash_[class_labels]
            class_labels = class_labels.to(device)
            images = torch.cat(images, dim=0).to(device)
            features = model(images)

            features, out = projection_head(features)
            out = out/0.1
            features = torch.cat([f.unsqueeze(1) for f in features.chunk(2)], dim=1)
            features = torch.nn.functional.normalize(features, dim=-1)
            sup_con_labels = class_labels
            sup_con_loss = SupConLoss()(features, labels=sup_con_labels)

            label = torch.cat([class_labels for _ in range(2)], dim=0)
            loss = criterion(out, label)

            # loss += criterion(features, label) / 2
            loss += sup_con_loss * 0.5
            loss_record.update(loss.item(), class_labels.size(0))
            optimizer.zero_grad()
            optimizer_w.zero_grad()
            loss.backward()
            optimizer.step()
            optimizer_w.step()
            tbar.set_postfix({
                'loss': loss.item(),
                'close-set acc': ((out.argmax(-1) == label).sum() / 256).item()
            })
        print('Train Epoch: {} Avg Loss: {:.4f} | Seen Class Acc: {:.4f} '.format(epoch, loss_record.avg,
                                                                                  train_acc_record.avg))

        if epoch %5 == 0:
        # if 1:
            with torch.no_grad():
                threshold_, class_feats, all_feats, targets = extract_label(model, val_loader, args)
                all_acc, old_acc, new_acc = test_on_the_fly(model, projection_head, unlabelled_train_loader, threshold_,
                                                            all_feats, targets,
                                                            class_feats, save_name='Train ACC Unlabelled',
                                                            args=args)

        # ----------------
            # LOG
            # ----------------
            args.writer.add_scalar('Loss', loss_record.avg, epoch)
            args.writer.add_scalar('Train Acc Labelled Data', train_acc_record.avg, epoch)
            args.writer.add_scalar('LR', get_mean_lr(optimizer), epoch)

            print('[AGE Train Accuracies]: All {:.4f} | Old {:.4f} | New {:.4f}'.format(all_acc, old_acc,
                                                                                  new_acc))
            # print('Test Accuracies: All {:.4f} | Old {:.4f} | New {:.4f}'.format(all_acc_test, old_acc_test,
            #                                                                         new_acc_test))

            # Step schedule
            exp_lr_scheduler.step()
            exp_lr_scheduler_w.step()

            torch.save(model.state_dict(), args.model_path)
            print("model saved to {}.".format(args.model_path))

            torch.save(projection_head.state_dict(), args.model_path[:-3] + '_proj_head.pt')
            print("projection head saved to {}.".format(args.model_path[:-3] + '_proj_head.pt'))


def test_on_the_fly(model, projection_head, test_loader, threshold_, val_feats, val_targets, class_feats, save_name,
                    args):
    model.eval()
    projection_head.eval()

    all_feats = []
    targets = np.array([])
    preds = np.array([])
    mask = np.array([])
    conf = np.array([])
    print('Collating features...')

    # First extract all features
    for batch_idx, (images, label, _) in enumerate(tqdm(test_loader)):
        images = images.cuda()

        # Pass features through base model and then additional learnable transform (linear layer)
        feats = model(images)
        feat, x_cls = projection_head(feats)
        x_cls = nn.Softmax(dim=1)(x_cls)
        feats = torch.nn.functional.normalize(feats, dim=-1)[:, :]
        preds = np.append(preds, x_cls.argmax(-1).cpu().numpy())
        _, argmax_k = torch.max(x_cls, axis=1)
        conf = np.append(conf, x_cls.max(-1)[0].detach().cpu().numpy())
        all_feats.append(feats[:, :].detach().cpu().numpy())
        targets = np.append(targets, label.cpu().numpy())
        mask = np.append(mask, np.array([True if x.item() in range(len(args.train_classes))
                                         else False for x in label]))

    mask = mask.astype(bool)
    all_feats = np.concatenate(all_feats)
    threshold = np.array([threshold_[i] for i in preds.astype(int)])
    mask_novel = threshold < conf


    all_acc, old_acc, new_acc = log_accs_from_preds(y_true=targets, y_pred=preds, mask=mask, eval_funcs=args.eval_funcs, save_name=save_name,
                                                    writer=None, print_output=False)
    print(f'[OSR Accuracy]      Overall: {(mask_novel == mask).mean():.4f}  | Novel Only: {(mask_novel[~mask] == mask[~mask]).mean():.4f}')
    print(f'[Close-set II Accuracy] All: {all_acc:.4f} | Old: {old_acc:.4f} | New: {new_acc:.4f}')

    if args.print_kmeans:
        kmeans = KMeans(n_clusters=args.num_labeled_classes + args.num_unlabeled_classes, random_state=0).fit(all_feats)
        preds_k = kmeans.labels_
        all_acc, old_acc, new_acc = log_accs_from_preds(y_true=targets, y_pred=preds_k, mask=mask, eval_funcs=args.eval_funcs, save_name=save_name,
                                                        writer=None, print_output=False)
        print(f'[K-means Accuracy]      All: {all_acc:.4f} | Old: {old_acc:.4f} | New: {new_acc:.4f}')

    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)

    AGE_est = AGE(all_feats, class_feats, val_feats, val_targets, args)

    AGE_pred = []
    for i, item in tqdm(enumerate(all_feats)):
        if ~mask_novel[i]:
            AGE_pred.append(AGE_est.add_old_points(i, item))
        else:
            AGE_pred.append(preds[i])
    AGE_pred = np.array(AGE_pred)


    all_acc, old_acc, new_acc = log_accs_from_preds(y_true=targets, y_pred=AGE_pred, mask=mask, eval_funcs=args.eval_funcs, save_name=save_name,
                                                    writer=args.writer, print_output=False)


    return all_acc, old_acc, new_acc




def seed_torch(seed):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)  # 为了禁止hash随机化，使得实验可复现
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # if you are using multi-GPU.
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description='cluster',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--batch_size', default=128, type=int)
    parser.add_argument('--num_workers', default=0, type=int)
    parser.add_argument('--eval_funcs', nargs='+', help='Which eval functions to use', default=['v2'])

    parser.add_argument('--warmup_model_dir', type=str, default=None)
    parser.add_argument('--model_name', type=str, default='vit_dino', help='Format is {model_name}_{pretrain}')
    parser.add_argument('--dataset_name', type=str, default='cub', help='options: cifar10, cifar100, scars')
    parser.add_argument('--prop_train_labels', type=float, default=0.5)
    parser.add_argument('--use_ssb_splits', type=str2bool, default=True)

    parser.add_argument('--grad_from_block', type=int, default=11)
    parser.add_argument('--lr', type=float, default=0.005)

    parser.add_argument('--epsilon', type=float, default=1e-4)
    parser.add_argument('--soft', type=float, default=2)
    parser.add_argument('--print_kmeans', type=str2bool, default=True)

    parser.add_argument('--save_best_thresh', type=float, default=None)
    parser.add_argument('--gamma', type=float, default=0.1)
    parser.add_argument('--momentum', type=float, default=0.9)
    parser.add_argument('--weight_decay', type=float, default=5e-5)
    parser.add_argument('--epochs', default=100, type=int)
    parser.add_argument('--exp_root', type=str, default=exp_root)
    parser.add_argument('--transform', type=str, default='imagenet')
    parser.add_argument('--seed', default=1, type=int)
    parser.add_argument('--method', type=str, default='PCA')

    parser.add_argument('--base_model', type=str, default='vit_dino')
    parser.add_argument('--temperature', type=float, default=1.0)
    parser.add_argument('--sup_con_weight', type=float, default=0.5)
    parser.add_argument('--n_views', default=2, type=int)
    parser.add_argument('--contrast_unlabel_only', type=str2bool, default=False)

    # ----------------------
    # Multiple Runs
    # ----------------------

    # ----------------------
    # INIT
    # ----------------------
    seed_torch(0)
    args = parser.parse_args()
    device = torch.device('cuda:0')
    args = get_class_splits(args)

    args.num_labeled_classes = len(args.train_classes)
    args.num_unlabeled_classes = len(args.unlabeled_classes)

    init_experiment(args, runner_name=['checkpoints'])
    print(f'Using evaluation function {args.eval_funcs[0]} to print results')

    # ----------------------
    # BASE MODEL
    # ----------------------
    if args.base_model == 'vit_dino':

        args.interpolation = 3
        args.crop_pct = 0.875
        pretrain_path = dino_pretrain_path

        model = vits.__dict__['vit_base']()

        state_dict = torch.load(pretrain_path, map_location='cpu')
        model.load_state_dict(state_dict)

        if args.warmup_model_dir is not None:
            print(f'Loading weights from {args.warmup_model_dir}')
            model.load_state_dict(torch.load(args.warmup_model_dir, map_location='cpu'))

        model.to(device)

        # NOTE: Hardcoded image size as we do not finetune the entire ViT model
        args.image_size = 224
        args.feat_dim = 768
        args.num_mlp_layers = 3
        args.code_dim = 12
        args.mlp_out_dim = args.num_labeled_classes

        # ----------------------
        # HOW MUCH OF BASE MODEL TO FINETUNE
        # ----------------------
        for m in model.parameters():
            m.requires_grad = False

        # Only finetune layers from block 'args.grad_from_block' onwards
        for name, m in model.named_parameters():
            if 'block' in name:
                block_num = int(name.split('.')[1])
                if block_num >= args.grad_from_block:
                    m.requires_grad = True

    else:

        raise NotImplementedError

    # --------------------
    # CONTRASTIVE TRANSFORM
    # --------------------

    train_transform, test_transform = get_transform(args.transform, image_size=args.image_size, args=args)
    train_transform = ContrastiveLearningViewGenerator(base_transform=train_transform, n_views=args.n_views)

    # --------------------
    # DATASETS
    # --------------------
    train_dataset, test_dataset, unlabelled_train_examples_test, datasets, labelled_dataset, val_dataset = get_val_datasets(
        args.dataset_name,
        train_transform,
        test_transform,
        args)

    meta_train = datasets['train_labelled']
    meta_train.transform = test_transform
    # --------------------
    # DATALOADERS
    # --------------------
    labelled_train_loader = DataLoader(labelled_dataset, num_workers=args.num_workers, batch_size=args.batch_size,
                                       shuffle=True, drop_last=True)
    unlabelled_train_loader = DataLoader(unlabelled_train_examples_test, num_workers=args.num_workers,
                                         batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, num_workers=args.num_workers,
                             batch_size=args.batch_size, shuffle=False)
    val_loader = DataLoader(val_dataset, num_workers=args.num_workers, batch_size=args.batch_size,
                                   shuffle=False, drop_last=False)
    # ----------------------
    # PROJECTION HEAD
    # ----------------------
    projection_head = vits.__dict__['OVAHead'](in_dim=args.feat_dim,
                                                out_dim=args.mlp_out_dim, nlayers=args.num_mlp_layers,
                                                code_dim=args.code_dim, class_num=args.num_labeled_classes)
    projection_head.to(device)

    # ----------------------
    # TRAIN
    # ----------------------
    train(projection_head, model, labelled_train_loader, test_loader, unlabelled_train_loader, val_loader,
          args)
