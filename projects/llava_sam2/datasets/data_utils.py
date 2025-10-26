import os
import json
import random
import math
import ast
import numpy as np
from collections import defaultdict
from scipy import sparse
from scipy.ndimage import binary_opening, binary_closing, label as label_structure, sum as sum_structure
from tqdm import tqdm
import torch
from torch.utils.data import Dataset, DataLoader, Sampler, Subset
from torch.utils.data.distributed import DistributedSampler
import torch.distributed as dist
import gc


class TorchTransform:
    def __init__(self, spatial_size):
        self.spatial_size = spatial_size  # (D, H, W)

    def __call__(self, data):
        image = data["image"]
        label = data["label"]
        pseudo_seg = data["pseudo_seg"]

        if image.ndim == 3:
            image = image[np.newaxis, ...]
        if label.ndim == 3:
            label = label[np.newaxis, ...]
        if pseudo_seg.ndim == 3:
            pseudo_seg = pseudo_seg[np.newaxis, ...]

        image = image.astype(np.float32)
        image = image - image.min()
        image = image / max(image.max(), 1e-8)

        image = torch.from_numpy(image).unsqueeze(0)
        label = torch.from_numpy(label).unsqueeze(0).float()
        pseudo_seg = torch.from_numpy(pseudo_seg).unsqueeze(0).float()

        image = torch.nn.functional.interpolate(image, size=self.spatial_size, mode='trilinear', align_corners=False)
        label = torch.nn.functional.interpolate(label, size=self.spatial_size, mode='nearest')
        pseudo_seg = torch.nn.functional.interpolate(pseudo_seg, size=self.spatial_size, mode='nearest')

        return {
            'image': image.squeeze(0),
            'label': label.squeeze(0),
            'pseudo_seg': pseudo_seg.squeeze(0),
            'organ': data['organ']
        }


class UniversalDataset:
    def __init__(self, data, root_path, transform, test_mode, organ_list):
        self.data = data
        self.transform = transform
        self.test_mode = test_mode
        organ_list.remove('background')
        self.target_list = organ_list
        self.root_path = root_path

    def __len__(self):
        return len(self.data)
    
    
    def is_valid_label(self, data_idx, organ_idx):
        item_dict = self.data[data_idx]
        gt_path = os.path.join(self.root_path, item_dict['label'])
        allmatrix_sp = sparse.load_npz(gt_path)
        gt_shape = ast.literal_eval(gt_path.split('.')[-2].split('_')[-1])
        gt_array = allmatrix_sp.toarray().reshape(gt_shape)
        return np.sum(gt_array[organ_idx])>0

    def get_item_from_index(self, data_idx, organ_idx):
        item_dict = self.data[data_idx]
        ct_path = os.path.join(self.root_path, item_dict['image'])
        gt_path = os.path.join(self.root_path, item_dict['label'])

        pseudo_seg_path = ct_path.replace('image.npy', 'pseudo_mask.npy')
        gt_shape = ast.literal_eval(gt_path.split('.')[-2].split('_')[-1])

        ct_array = np.load(ct_path)[0]
        allmatrix_sp = sparse.load_npz(gt_path)
        gt_array = allmatrix_sp.toarray().reshape(gt_shape)[organ_idx]
        gt_array = np.expand_dims(gt_array, axis=0)

        organ_name = self.target_list[organ_idx]

        if self.test_mode:
            item = {
                'image': ct_array,
                'label': gt_array
            }
        else:
            pseudo_seg_array = np.load(pseudo_seg_path).squeeze()
            pseudo_seg_array = np.expand_dims(pseudo_seg_array, axis=0)
            item = {
                'image': ct_array,
                'label': gt_array,
                'pseudo_seg': pseudo_seg_array,
                'organ': organ_name
            }

        if self.transform:
            item = self.transform(item)

        item['organ_name'] = organ_name
        item['organ_name_list'] = self.target_list
        item['post_label'] = item['label']
        item['pseudo_seg_cleaned'] = self.cleanse_pseudo_label(item['pseudo_seg'])

        return self.std_keys(item)

    def std_keys(self, post_item):
        keys_to_remain = ['image', 'post_label', 'organ_name', 'pseudo_seg_cleaned']
        return {k: v for k, v in post_item.items() if k in keys_to_remain}

    def cleanse_pseudo_label(self, pseudo_seg):
        total_voxels = pseudo_seg.numel()
        threshold = total_voxels * 0.001
        unique_values = torch.unique(pseudo_seg)

        for value in unique_values:
            if (pseudo_seg == value).sum() < threshold:
                pseudo_seg[pseudo_seg == value] = -1

        for label in torch.unique(pseudo_seg):
            if label == -1:
                continue

            binary_mask = pseudo_seg == label
            open_mask = binary_opening(binary_mask.squeeze())
            close_mask = binary_closing(open_mask)
            processed_mask = torch.tensor(close_mask)

            labeled_mask, num_labels = label_structure(processed_mask)
            label_sizes = sum_structure(processed_mask, labeled_mask, range(num_labels + 1))
            small_labels = np.where(label_sizes < threshold)[0]
            for l in small_labels:
                processed_mask[labeled_mask == l] = False

            pseudo_seg[binary_mask] = -1
            pseudo_seg[processed_mask.unsqueeze(0)] = label

        return pseudo_seg


class UnionDataset(Dataset):
    def __init__(self, datasets, valid_index_path='valid_samples.txt'):
        self.datasets = datasets
        if valid_index_path is not None and os.path.exists(valid_index_path):
            self.index_map = []
            with open(valid_index_path, 'r') as f:
                for line in f:
                    ds_idx, data_idx, organ_idx = map(int, line.strip().split(','))
                    self.index_map.append((ds_idx, data_idx, organ_idx))
            print(f"Loaded valid index map from {valid_index_path}, total {len(self.index_map)} samples.")
        else:
            self.index_map = []
            for ds_idx, ds in enumerate(datasets):
                for data_idx in range(len(ds)):
                    for organ_idx in range(len(ds.target_list)):
                        if ds.is_valid_label(data_idx, organ_idx):
                            self.index_map.append((ds_idx, data_idx, organ_idx))

            if valid_index_path is not None:
                with open(valid_index_path, 'w') as f:
                    for tpl in self.index_map:
                        f.write(','.join(map(str, tpl)) + '\n')
                print(f"Saved valid index map to {valid_index_path}, total {len(self.index_map)} samples.")

    def __len__(self):
        return len(self.index_map)

    def __getitem__(self, idx):
        ds_idx, data_idx, organ_idx = self.index_map[idx]
        return self.datasets[ds_idx].get_item_from_index(data_idx, organ_idx)


def build_union_dataset(root_path, dataset_codes, transform):
    datasets = []
    for code in dataset_codes:
        json_path = os.path.join(root_path, code, f"{code}.json")
        with open(json_path, 'r') as f:
            dataset_dict = json.load(f)
        data_list = dataset_dict['train']
        labels = list(dataset_dict['labels'].values())
        ds = UniversalDataset(data_list, root_path, transform, test_mode=False, organ_list=labels)
        datasets.append(ds)
    print(f"Loaded union dataset: {sum(len(d.data) * len(d.target_list) for d in datasets)} samples")
    return UnionDataset(datasets)


def collate_fn(batch):
    images = [item['image'] for item in batch]
    post_labels = [item['post_label'] for item in batch]
    pseudo_segs = [item['pseudo_seg_cleaned'] for item in batch]
    organs = [item['organ_name'] for item in batch]
    return {
        'image': torch.stack(images, dim=0),
        'post_label': torch.stack(post_labels, dim=0),
        'pseudo_seg_cleaned': torch.stack(pseudo_segs, dim=0),
        'organ_name': organs
    }


class CategoryBalancedDistributedSampler(Sampler):
    def __init__(self, dataset, samples_per_class=1, num_replicas=None, rank=None, shuffle=True, seed=0):
        self.dataset = dataset
        self.samples_per_class = samples_per_class
        self.shuffle = shuffle
        self.seed = seed

        if num_replicas is None:
            if not torch.distributed.is_available():
                raise RuntimeError("Requires distributed package to be available")
            num_replicas = torch.distributed.get_world_size()
        if rank is None:
            rank = torch.distributed.get_rank()

        self.num_replicas = num_replicas
        self.rank = rank
        self.epoch = 0
        self.organ_to_indices = self._build_index()

        self.total_size = self.samples_per_class * len(self.organ_to_indices)
        self.num_samples = int(math.ceil(self.total_size / self.num_replicas))

    def _build_index(self):
        organ_to_indices = defaultdict(list)
        for idx, (ds_idx, data_idx, organ_idx) in enumerate(self.dataset.index_map):
            organ_name = self.dataset.datasets[ds_idx].target_list[organ_idx]
            organ_to_indices[organ_name].append(idx)

        return organ_to_indices

    def __iter__(self):
        g = torch.Generator()
        g.manual_seed(self.seed + self.epoch)

        sampled_indices = []
        for organ, indices in self.organ_to_indices.items():
            if self.shuffle:
                indices = indices.copy()
                random.shuffle(indices)
            chosen = indices[:self.samples_per_class]
            sampled_indices.extend(chosen)
            
        if self.shuffle:
            random.shuffle(sampled_indices)

        padding_size = self.total_size - len(sampled_indices)
        if padding_size > 0:
            sampled_indices += sampled_indices[:padding_size]

        assert len(sampled_indices) == self.total_size
        
        start = self.rank * self.num_samples
        end = start + self.num_samples

        #print(f"[Rank {self.rank}] Number of sampled indices: {len(sampled_indices[start:end])}")

        return iter(sampled_indices[start:end])

    def __len__(self):
        return self.num_samples

    def set_epoch(self, epoch):
        self.epoch = epoch


def get_loader(args, full_dataset):
    world_size = dist.get_world_size() if args.dist else 1
    rank = dist.get_rank() if args.dist else 0

    base_sampler = CategoryBalancedDistributedSampler(
        dataset=full_dataset,
        samples_per_class=args.samples_per_class,
        shuffle=True,
        seed=getattr(args, 'seed', 0),
        num_replicas=1,
        rank=0
    )
    all_indices = list(base_sampler)

    total_samples = len(all_indices)
    samples_per_rank = total_samples // world_size
    start = rank * samples_per_rank
    end = start + samples_per_rank
    per_rank_indices = all_indices[start:end]


    subset = Subset(full_dataset, per_rank_indices)

    loader = DataLoader(
        subset,
        batch_size=args.batch_size,
        shuffle=False,
        sampler=None,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=True,
        collate_fn=collate_fn
    )

    return loader, base_sampler

