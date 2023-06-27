import torch
import pandas as pd
from torch.utils.data import TensorDataset, DataLoader, Subset, Dataset
import numpy as np
import os
from string import punctuation
from collections import Counter


class ModRobDataset(Dataset):
    def __init__(self, data_dir, data_type, device):
        self.robot_list = []
        self.data_dir = data_dir
        self.device = device
        self.data_type = data_type
        for filename in os.listdir(data_dir):
            if filename.endswith('.npy') and 'Binary_Assembly_r' in filename:
                file_split = filename.split(':')
                robot_name = file_split[1]
                self.robot_list.append(robot_name)

    def __len__(self):
        return len(self.robot_list)

    def __getitem__(self, item):
        try:
            input_name = self.data_dir + '/Binary_Assembly_r:' + self.robot_list[item]
        except TypeError:
            input_name = self.data_dir / f'Binary_Assembly_r:{self.robot_list[item]}'
        try:
            label_name = self.data_dir + '/Grid_Workspace_r:' + self.robot_list[item]
        except TypeError:
            label_name = self.data_dir / f'Grid_Workspace_r:{self.robot_list[item]}'
        inputs = np.load(input_name, allow_pickle=True)
        labels = np.load(label_name, allow_pickle=True)
        inputs = torch.from_numpy(inputs.astype('float32')).to(self.device)
        labels = torch.from_numpy(labels.astype('float32')).to(self.device)

        if self.data_type == '2d':
            # transform labels into 2d space
            non_zero_indices = torch.nonzero(labels)
            twodim_labels = labels[:, :, non_zero_indices[0, -1]]
            non_zero_indices_two = torch.nonzero(twodim_labels)
            labels = twodim_labels
        return inputs, labels

def custom_collate_fn(batch):
    # Pad the variable-sized inputs to the maximum length in the batch
    max_length = max([sample.size(0) for sample, _ in batch])
    padded_inputs = []
    labels = []
    for input, label in batch:
        padded_input = torch.nn.functional.pad(input, (0, 0, 0, max_length - input.size(0)))
        padded_inputs.append(padded_input)
        labels.append(label)

    padded_inputs = torch.stack(padded_inputs)
    labels = torch.stack(labels)

    return padded_inputs, labels


def get_dataloaders(batch_size, data_dir, data_type, device):
    dataset = ModRobDataset(data_dir, data_type, device)

    # create train/val-split from dataset
    #dataset, rest = torch.utils.data.random_split(dataset, [5, len(dataset) - 5])
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_data, val_data = torch.utils.data.random_split(dataset, [train_size, val_size])

    # get input size from a sample
    sample_input, sample_label = dataset[0]
    input_size = sample_input.size(-1)
    output_size = sample_label.size(-1)

    # get dataloaders
    train_loader = DataLoader(train_data, shuffle=True, batch_size=batch_size, collate_fn=custom_collate_fn)
    val_loader = DataLoader(val_data, shuffle=True, batch_size=batch_size, collate_fn=custom_collate_fn)

    return train_loader, val_loader, input_size, output_size


def get_dummyloaders(batch_size):
    # Read in CSV files
    datafile = '../IMDB Dataset.csv'
    df = pd.read_csv(datafile)

    # Pre-processing steps
    # to lowercase
    df['review'] = df['review'].apply(lambda x: x.lower())
    # remove symbols
    df['clean_text'] = df['review'].apply(lambda x: ''.join([c for c in x if c not in punctuation]))

    # perform word encoding
    # get review lengths
    df['len_review'] = df['clean_text'].apply(lambda x: len(x))
    # extract words, count and sort by frequency
    all_text = df['clean_text'].tolist()
    all_text = ' '.join(all_text)
    all_words = all_text.split()
    word_counts = Counter(all_words)
    sorted_words = word_counts.most_common(len(word_counts))  # returns top 'len(word_counts)' of elements
    # convert words to integer encodings
    vocab_to_int = {w: i + 1 for i, (w, c) in enumerate(sorted_words)}
    vocab_size = len(vocab_to_int)

    reviews_split = df['clean_text'].tolist()
    reviews_int = []
    for review in reviews_split:
        r = [vocab_to_int[w] for w in review.split()]
        reviews_int.append(r)

    # get label encodings
    labels_split = df['sentiment'].tolist()
    encoded_labels = np.array([1 if label == 'positive' else 0 for label in labels_split])

    # Remove outliers, truncate and pad
    reviews_len = [len(x) for x in reviews_int]
    reviews_int = [reviews_int[i] for i, l in enumerate(reviews_len) if l > 0]

    def pad_features(reviews_int, seq_length):
        """ Return features with each review padded with 0's or truncated to the input seq_length"""
        features = np.zeros((len(reviews_int), seq_length), dtype=int)
        for i, review in enumerate(reviews_int):
            review_len = len(review)
            if review_len <= seq_length:
                zeroes = list(np.zeros(seq_length - review_len))
                new = zeroes + review
            elif review_len > seq_length:
                new = review[0:seq_length]
            features[i, :] = np.array(new)
        return features

    features = pad_features(reviews_int, 200)

    # Create Datasets and DataLoaders

    x_train = torch.from_numpy(features[0:int(0.8 * len(features))])
    y_train = torch.from_numpy(encoded_labels[0:int(0.8 * len(features))])
    x_val = torch.from_numpy(features[int(0.8 * len(features)):])
    y_val = torch.from_numpy(encoded_labels[int(0.8 * len(features)):])

    train_data = TensorDataset(x_train, y_train)
    val_data = TensorDataset(x_val, y_val)
    train_indices = range(0, 5000)
    val_indices = range(0, 1000)
    train_subset = Subset(train_data, train_indices)
    val_subset = Subset(val_data, val_indices)

    train_loader = DataLoader(train_subset, shuffle=True, batch_size=batch_size)
    val_loader = DataLoader(val_subset, shuffle=True, batch_size=batch_size)

    return train_loader, val_loader, vocab_size
