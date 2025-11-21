import torch
import numpy as np
from sklearn.decomposition import PCA, FastICA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.cross_decomposition import PLSRegression
from sklearn.random_projection import GaussianRandomProjection
from sklearn.neighbors import NeighborhoodComponentsAnalysis
from sklearn.covariance import LedoitWolf

class AGE:
    def __init__(self, class_feats_, val_feats, val_targets, args, lw_window=32):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.lw_window = lw_window  
        method = {
            "PCA": lambda: PCA(n_components=42),
            "LDA": lambda: LinearDiscriminantAnalysis(n_components=32),
            "ICA": lambda: FastICA(n_components=42, random_state=0),
            "RandomProjection": lambda: GaussianRandomProjection(n_components=32, random_state=0),
            "PLS": lambda: PLSRegression(n_components=32),
            "NCA": lambda: NeighborhoodComponentsAnalysis(n_components=32, random_state=0),
        }
        supervised = {"LDA", "PLS", "NCA"}

        self.known_class = int(args.num_labeled_classes)
        self.soft = float(args.soft)
        self.epsilon = float(args.epsilon)

        self.model = method[args.method]()
        if args.method in supervised:
            self.model.fit(val_feats, val_targets)
            val_feats_t = self.model.transform(val_feats)
            class_feats_t = self.model.transform(class_feats_)
        else:
            val_feats_t = self.model.fit_transform(val_feats)
            class_feats_t = self.model.transform(class_feats_)

        self.val_feats = torch.tensor(val_feats_t, dtype=torch.float32, device=self.device)
        self.val_targets = torch.tensor(val_targets, dtype=torch.long, device=self.device)
        self.class_feats_ = torch.tensor(class_feats_t, dtype=torch.float32, device=self.device)

        self.count = []
        self.est_cov_list = []
        self.cov_known = []
        self.L_list = []
        self.new_recent_feats = []  
        self.num_classes = self.class_feats_.shape[0]

        self._init_cov()

    def _cholesky_safe(self, cov):
        cov = 0.5 * (cov + cov.T)
        try:
            return torch.linalg.cholesky(cov)
        except RuntimeError:
            return torch.linalg.cholesky(cov + torch.eye(cov.shape[0], device=cov.device) * max(self.epsilon,1e-6))

    def _init_cov(self):
        D = self.val_feats.shape[1]
        epsI = torch.eye(D, device=self.device) * self.epsilon
        self.cov_matrix = torch.from_numpy(np.cov(self.val_feats.cpu().numpy(), rowvar=False)).to(self.device) + epsI
        for i in range(self.known_class):
            idx = (self.val_targets == i).cpu().numpy()
            cnt = idx.sum()
            if cnt <= 1:
                cov_i = self.cov_matrix.clone()
            else:
                Xi = self.val_feats[idx].cpu().numpy()
                lw = LedoitWolf().fit(Xi)
                cov_i = torch.tensor(lw.covariance_, device=self.device, dtype=torch.float32)
                cov_i = cnt/(cnt+self.soft)*cov_i + self.soft/(cnt+self.soft)*self.cov_matrix
            cov_i += epsI
            self.cov_known.append(cov_i)
            self.L_list.append(self._cholesky_safe(cov_i))

    def _pdf_batch(self, x):
        D = x.shape[0]
        L_stack = torch.stack(self.L_list, dim=0)
        delta = (x.unsqueeze(0) - self.class_feats_).unsqueeze(-1)
        y = torch.linalg.solve_triangular(L_stack, delta, upper=False)
        mahal = (y**2).sum(dim=(1,2))
        diagL = torch.diagonal(L_stack, dim1=1, dim2=2)
        logdet = 2.0 * diagL.log().sum(dim=1)
        const = -0.5 * (D * torch.log(torch.tensor(2*np.pi, device=self.device)))
        log_pdf = const - 0.5*(logdet + mahal)
        return torch.exp(log_pdf)

    def add_old_points(self, i, item_np):
        x = torch.tensor(self.model.transform(item_np.reshape(1,-1))[0], dtype=torch.float32, device=self.device)
        probs = self._pdf_batch(x)
        max_idx = int(torch.argmax(probs).item())

        if max_idx < self.known_class:
            prior = torch.stack(self.cov_known).mean(dim=0)
            self.class_feats_ = torch.vstack([self.class_feats_, x])
            self.cov_known.append(prior.clone())
            self.est_cov_list.append(prior.clone())
            self.count.append(1)
            self.new_recent_feats.append([x])
            self.L_list.append(self._cholesky_safe(prior))
            self.num_classes += 1
            return self.num_classes-1
        else:
            pred_all = max_idx
            pred_new = pred_all - self.known_class
            if pred_new >= len(self.count):
                self.count.extend([0]*(pred_new-len(self.count)+1))
                self.est_cov_list.extend([self.cov_matrix.clone()]*(pred_new-len(self.est_cov_list)+1))
                self.new_recent_feats.extend([[]]*(pred_new-len(self.new_recent_feats)+1))

            self.count[pred_new] += 1
            cnt = self.count[pred_new]
            old_mu = self.class_feats_[pred_all]
            new_mu = ((cnt-1)*old_mu + x)/cnt
            self.class_feats_[pred_all] = new_mu


            recent_feats = self.new_recent_feats[pred_new]
            recent_feats.append(x)
            if len(recent_feats) > self.lw_window:
                recent_feats.pop(0)
            self.new_recent_feats[pred_new] = recent_feats

            if len(recent_feats) > 1:
                Xi = torch.stack(recent_feats).cpu().numpy()
                lw = LedoitWolf().fit(Xi)
                cov_new = torch.tensor(lw.covariance_, device=self.device, dtype=torch.float32)
            else:
                delta = x - new_mu
                cov_new = delta.unsqueeze(1) @ delta.unsqueeze(0)

            cov_final = cnt/(cnt+self.soft)*cov_new + self.soft/(cnt+self.soft)*self.cov_matrix + torch.eye(x.shape[0], device=self.device)*self.epsilon
            self.est_cov_list[pred_new] = cov_new
            self.cov_known[pred_all] = cov_final
            self.L_list[pred_all] = self._cholesky_safe(cov_final)
            return pred_all
