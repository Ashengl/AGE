import argparse
import os
import random
import time

from torch.utils.data import DataLoader
import numpy as np
from sklearn.cluster import KMeans
import torch

from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.decomposition import FastICA
from sklearn.cross_decomposition import PLSRegression
from sklearn.random_projection import GaussianRandomProjection
from sklearn.neighbors import NeighborhoodComponentsAnalysis
from sklearn.covariance import LedoitWolf


class AGE:

    def __init__(self, all_feats, class_feats_, val_feats, val_targets, args):
        method = {
            "PCA": lambda: PCA(n_components=42),
            "LDA": lambda: LinearDiscriminantAnalysis(n_components=32),
            "ICA": lambda: FastICA(n_components=42, random_state=0),
            "RandomProjection": lambda: GaussianRandomProjection(n_components=32, random_state=0),
            "PLS": lambda: PLSRegression(n_components=32),
            "NCA": lambda: NeighborhoodComponentsAnalysis(n_components=32, random_state=0),
        }
        supervised = {"LDA", "PLS", "NCA"}

        self.known_class = args.num_labeled_classes
        self.all_feats = all_feats
        self.class_feats_ = class_feats_
        constructor = method[args.method]
        self.model = constructor()
        self.val_feats = val_feats
        self.val_targets = val_targets
        self.count = []
        self.inv_cov_list = []
        self.soft = args.soft
        self.epsilon = args.epsilon
        self.new_feats = []
        if args.method in supervised:
            self.model.fit(val_feats, val_targets)
            self.val_feats = self.model.transform(val_feats)
        else:
            self.val_feats = self.model.fit_transform(val_feats)
        self.init_cov()

    def pdf(self, x, mu, inv_cov, cov):
        d = x.shape[0]
        delta = x - mu
        mahal = delta @ inv_cov @ delta
        sign, logdet = np.linalg.slogdet(cov)

        log_pdf = -0.5 * (d * np.log(2 * np.pi) + logdet + mahal)
        pdf_val = np.exp(log_pdf)  # 最后一步再exp

        return pdf_val

    def init_cov(self):

        self.cov_matrix = np.cov(self.val_feats, rowvar=False) + np.eye(self.val_feats.shape[1]) * self.epsilon
        self.cov_known, self.known_feat = [], []
        for i in range(self.known_class):
            cnt = sum(self.val_targets == i)
            self.known_feat.append(self.val_feats[self.val_targets == i])
            if cnt <= 1:
                self.cov_known.append(self.cov_matrix + np.eye(self.val_feats.shape[1]) * self.epsilon)
            else:
                lw = LedoitWolf().fit(self.val_feats[self.val_targets == i])  # X 是 (n_samples, n_features) 的数组
                cov = lw.covariance_  # 稳定的协方差矩阵估计
                self.cov_known.append(cnt / (cnt + self.soft) * cov + self.soft / (cnt + self.soft) * self.cov_matrix + np.eye(
                    self.val_feats.shape[1]) * self.epsilon)

        for i in range(self.known_class):
            self.inv_cov_list.append(np.linalg.inv(self.cov_known[i]))

        self.all_feats = self.model.transform(self.all_feats)
        self.class_feats_ = self.model.transform(self.class_feats_)

    def add_old_points(self, i, item):
        item = self.model.transform(item.reshape(1, -1))[0]
        cls = len(self.class_feats_)
        prob = []
        for j, inv_cov, mu, cov in zip(range(len(self.class_feats_)), self.inv_cov_list, self.class_feats_,
                                       self.cov_known):
            prob.append(self.pdf(item, mu=mu, inv_cov=inv_cov, cov=cov))

        logit = np.linalg.norm(item - self.class_feats_, axis=1)
        topk_indices = np.argsort(logit)[:]
        # topk_indices = np.argsort(logit)[-3:]
        mask_act = np.zeros_like(logit, dtype=bool)
        mask_act[topk_indices] = True

        prior = np.mean([c for msk, c in zip(mask_act, self.cov_known) if msk], axis=0)
        prob = np.array(prob)
        prob[:self.known_class] = prob[:self.known_class]
        if prob.argmax() < self.known_class:

            self.class_feats_ = np.vstack([self.class_feats_, item])
            self.cov_known.append(prior)
            self.count.append(1)
            self.new_feats.append([item])
            self.inv_cov_list.append(np.linalg.inv(prior))
            return len(self.class_feats_) - 1
        else:
            pred_all = prob.argmax()
            pred_new = int(pred_all - self.known_class)
            self.count[pred_new] += 1
            self.new_feats[pred_new].append(item)
            # target_feats = class_feats_[len(args.train_classes):]
            self.class_feats_[pred_all] = ((self.count[pred_new] - 1) * self.class_feats_[pred_all] + item) / \
                                          self.count[pred_new]
            cnt = self.count[pred_new]
            lw = LedoitWolf().fit(self.new_feats[pred_new])  # X 是 (n_samples, n_features) 的数组
            cov = lw.covariance_  # 稳定的协方差矩阵估计
            self.cov_known[pred_all] = cnt / (cnt + self.soft) * cov + self.soft / (
                        cnt + self.soft) * self.cov_matrix + np.eye(
                self.val_feats.shape[1]) * self.epsilon

            # cov_known[pred_all] = cnt / (cnt + soft_) * cov_known[pred_all] + soft_ / (cnt + soft_) * prior

            self.inv_cov_list[pred_all] = np.linalg.inv(self.cov_known[pred_all])
            return prob.argmax()