# dataloader.py
import pandas as pd
import numpy as np
import torch
from torch.utils.data import TensorDataset
from torch.utils.data import DataLoader
import os
import random
from sklearn.model_selection import train_test_split
from utils.util import write_to_txt


class DF():
    def __init__(self, args):
        self.normalization = True
        self.normalization_method = args.normalization_method  # min-max, z-score
        self.args = args

    def _3_sigma(self, Ser1):
        '''
        :param Ser1:
        :return: index
        '''
        rule = (Ser1.mean() - 3 * Ser1.std() > Ser1) | (Ser1.mean() + 3 * Ser1.std() < Ser1)
        index = np.arange(Ser1.shape[0])[rule]
        return index

    def delete_3_sigma(self, df):
        '''
        :param df: DataFrame
        :return: DataFrame
        '''
        df = df.replace([np.inf, -np.inf], np.nan)
        df = df.dropna()
        df = df.reset_index(drop=True)

        out_index = []
        for col in df.columns:
            index = self._3_sigma(df[col])
            out_index.extend(index)
        out_index = list(set(out_index))
        df = df.drop(out_index, axis=0)
        df = df.reset_index(drop=True)
        return df

    def read_one_csv(self, file_name, nominal_capacity=None):
        '''
        read a csv file and return a DataFrame
        :param file_name: str
        :return: DataFrame
        '''
        df = pd.read_csv(file_name)
        df.insert(df.shape[1] - 1, 'cycle index', np.arange(df.shape[0]))

        df = self.delete_3_sigma(df)

        if nominal_capacity is not None:
            df['capacity'] = df['capacity'] / nominal_capacity
            f_df = df.iloc[:, :-1]
            if self.normalization_method == 'min-max':
                f_df = 2 * (f_df - f_df.min()) / (f_df.max() - f_df.min()) - 1
            elif self.normalization_method == 'z-score':
                f_df = (f_df - f_df.mean()) / f_df.std()
            df.iloc[:, :-1] = f_df

        return df

    def load_one_battery(self, path, nominal_capacity=None):
        '''
        Read a csv file and divide the data into x and y (pair version)
        '''
        df = self.read_one_csv(path, nominal_capacity)
        x = df.iloc[:, :-1].values
        y = df.iloc[:, -1].values
        x1 = x[:-1]
        x2 = x[1:]
        y1 = y[:-1]
        y2 = y[1:]
        return (x1, y1), (x2, y2)

    def load_all_battery(self, path_list, nominal_capacity):
        '''
        pair version dataloader (original PINN4SOH)
        '''
        X1, X2, Y1, Y2 = [], [], [], []
        if self.args.log_dir is not None and self.args.save_folder is not None:
            save_name = os.path.join(self.args.save_folder, self.args.log_dir)
            write_to_txt(save_name, 'data path:')
            write_to_txt(save_name, str(path_list))

        for path in path_list:
            (x1, y1), (x2, y2) = self.load_one_battery(path, nominal_capacity)
            X1.append(x1)
            X2.append(x2)
            Y1.append(y1)
            Y2.append(y2)

        X1 = np.concatenate(X1, axis=0)
        X2 = np.concatenate(X2, axis=0)
        Y1 = np.concatenate(Y1, axis=0)
        Y2 = np.concatenate(Y2, axis=0)

        tensor_X1 = torch.from_numpy(X1).float()
        tensor_X2 = torch.from_numpy(X2).float()
        tensor_Y1 = torch.from_numpy(Y1).float().view(-1, 1)
        tensor_Y2 = torch.from_numpy(Y2).float().view(-1, 1)

        # Condition 1
        split = int(tensor_X1.shape[0] * 0.8)
        train_X1, test_X1 = tensor_X1[:split], tensor_X1[split:]
        train_X2, test_X2 = tensor_X2[:split], tensor_X2[split:]
        train_Y1, test_Y1 = tensor_Y1[:split], tensor_Y1[split:]
        train_Y2, test_Y2 = tensor_Y2[:split], tensor_Y2[split:]

        train_X1, valid_X1, train_X2, valid_X2, train_Y1, valid_Y1, train_Y2, valid_Y2 = \
            train_test_split(train_X1, train_X2, train_Y1, train_Y2, test_size=0.2, random_state=420)

        train_loader = DataLoader(TensorDataset(train_X1, train_X2, train_Y1, train_Y2),
                                  batch_size=self.args.batch_size,
                                  shuffle=True)
        valid_loader = DataLoader(TensorDataset(valid_X1, valid_X2, valid_Y1, valid_Y2),
                                  batch_size=self.args.batch_size,
                                  shuffle=True)
        test_loader = DataLoader(TensorDataset(test_X1, test_X2, test_Y1, test_Y2),
                                 batch_size=self.args.batch_size,
                                 shuffle=False)

        # Condition 2
        train_X1, valid_X1, train_X2, valid_X2, train_Y1, valid_Y1, train_Y2, valid_Y2 = \
            train_test_split(tensor_X1, tensor_X2, tensor_Y1, tensor_Y2, test_size=0.2, random_state=420)
        train_loader_2 = DataLoader(TensorDataset(train_X1, train_X2, train_Y1, train_Y2),
                                    batch_size=self.args.batch_size,
                                    shuffle=True)
        valid_loader_2 = DataLoader(TensorDataset(valid_X1, valid_X2, valid_Y1, valid_Y2),
                                    batch_size=self.args.batch_size,
                                    shuffle=True)

        # Condition 3
        test_loader_3 = DataLoader(TensorDataset(tensor_X1, tensor_X2, tensor_Y1, tensor_Y2),
                                   batch_size=self.args.batch_size,
                                   shuffle=False)

        loader = {'train': train_loader, 'valid': valid_loader, 'test': test_loader,
                  'train_2': train_loader_2, 'valid_2': valid_loader_2,
                  'test_3': test_loader_3}
        return loader

    # ==========================================================================
    # Sequence version (for Mamba) —— 修复版
    # ==========================================================================
    def load_one_battery_seq(self, path, nominal_capacity=None):
        '''
        读取单块电池，返回完整序列 x [T, D], y [T]
        处理方式与 read_one_csv 保持一致
        '''
        df = pd.read_csv(path)
        df.insert(df.shape[1] - 1, 'cycle index', np.arange(df.shape[0]))
        df = self.delete_3_sigma(df)

        if nominal_capacity is not None:
            df['capacity'] = df['capacity'] / nominal_capacity
            f_df = df.iloc[:, :-1]
            if self.normalization_method == 'min-max':
                f_df = 2 * (f_df - f_df.min()) / (f_df.max() - f_df.min()) - 1
            elif self.normalization_method == 'z-score':
                f_df = (f_df - f_df.mean()) / f_df.std()
            df.iloc[:, :-1] = f_df

        x = df.iloc[:, :-1].values
        y = df.iloc[:, -1].values
        return x, y

    def load_all_battery_seq(self, path_list, nominal_capacity, mode='train'):
        '''
        【修复】不再对传入列表做二次 80/20/20 划分。
        mode='train': 传入的已经是训练电池列表，只内部划 train/valid
        mode='test' : 传入的已经是测试电池列表，全部作为 test
        '''
        if self.args.log_dir is not None and self.args.save_folder is not None:
            save_name = os.path.join(self.args.save_folder, self.args.log_dir)
            write_to_txt(save_name, 'data path:')
            write_to_txt(save_name, str(path_list))

        # 排序保证划分可复现
        path_list = sorted(path_list)

        batteries = []
        for path in path_list:
            x, y = self.load_one_battery_seq(path, nominal_capacity)
            batteries.append((x, y))

        if mode == 'test':
            return {
                'train': None,
                'valid': None,
                'test': self._make_seq_dataloader(batteries, shuffle=False)
            }

        # mode == 'train': 只划 train / valid
        tr_split = int(len(batteries) * 0.8)
        if tr_split == 0:
            # small sample 保护：电池太少时 train/valid 共用
            train_b = batteries
            valid_b = batteries
        else:
            train_b = batteries[:tr_split]
            valid_b = batteries[tr_split:]

        return {
            'train': self._make_seq_dataloader(train_b, shuffle=True),
            'valid': self._make_seq_dataloader(valid_b, shuffle=False),
            'test': None
        }

    def _make_seq_dataloader(self, batteries, shuffle=True):
        '''
        把多块电池 padding 到同一长度，返回 (x_seq, y_seq, mask) 的 DataLoader
        '''
        if len(batteries) == 0:
            return None

        max_len = max(len(y) for _, y in batteries)

        X_list, Y_list, M_list = [], [], []
        for x, y in batteries:
            T = len(y)
            pad_len = max_len - T
            x_padded = np.pad(x, ((0, pad_len), (0, 0)), mode='constant')
            y_padded = np.pad(y, (0, pad_len), mode='constant')
            m = np.zeros(max_len)
            m[:T] = 1.0
            X_list.append(x_padded)
            Y_list.append(y_padded)
            M_list.append(m)

        tensor_X = torch.from_numpy(np.array(X_list)).float()
        tensor_Y = torch.from_numpy(np.array(Y_list)).float()
        tensor_M = torch.from_numpy(np.array(M_list)).float()

        return DataLoader(
            TensorDataset(tensor_X, tensor_Y, tensor_M),
            batch_size=self.args.batch_size,
            shuffle=shuffle
        )


class XJTUdata(DF):
    def __init__(self, root, args):
        super(XJTUdata, self).__init__(args)
        self.root = root
        self.file_list = os.listdir(root)
        self.variables = pd.read_csv(os.path.join(root, self.file_list[0])).columns
        self.num = len(self.file_list)
        self.batch_names = ['2C', '3C', 'R2.5', 'R3', 'RW', 'satellite']
        self.batch_size = args.batch_size

        if self.normalization:
            self.nominal_capacity = 2.0
        else:
            self.nominal_capacity = None

    def read_one_batch(self, batch='2C'):
        if isinstance(batch, int):
            batch = self.batch_names[batch]
        assert batch in self.batch_names, 'batch must be in {}'.format(self.batch_names)
        file_list = []
        for i in range(self.num):
            if batch in self.file_list[i]:
                path = os.path.join(self.root, self.file_list[i])
                file_list.append(path)
        return self.load_all_battery(path_list=file_list, nominal_capacity=self.nominal_capacity)

    def read_all(self, specific_path_list=None):
        if specific_path_list is None:
            file_list = []
            for file in self.file_list:
                path = os.path.join(self.root, file)
                file_list.append(path)
            return self.load_all_battery(path_list=file_list, nominal_capacity=self.nominal_capacity)
        else:
            return self.load_all_battery(path_list=specific_path_list, nominal_capacity=self.nominal_capacity)

    def read_all_seq(self, specific_path_list=None, mode='train'):
        if specific_path_list is None:
            file_list = [os.path.join(self.root, f) for f in self.file_list]
        else:
            file_list = specific_path_list
        return self.load_all_battery_seq(
            path_list=file_list,
            nominal_capacity=self.nominal_capacity,
            mode=mode
        )


class HUSTdata(DF):
    def __init__(self, root='../data/HUST data', args=None):
        super(HUSTdata, self).__init__(args)
        self.root = root
        if self.normalization:
            self.nominal_capacity = 1.1
        else:
            self.nominal_capacity = None

    def read_all(self, specific_path_list=None):
        if specific_path_list is None:
            file_list = []
            files = os.listdir(self.root)
            for file in files:
                path = os.path.join(self.root, file)
                file_list.append(path)
            return self.load_all_battery(path_list=file_list, nominal_capacity=self.nominal_capacity)
        else:
            return self.load_all_battery(path_list=specific_path_list, nominal_capacity=self.nominal_capacity)

    def read_all_seq(self, specific_path_list=None, mode='train'):
        if specific_path_list is None:
            file_list = [os.path.join(self.root, f) for f in os.listdir(self.root)]
        else:
            file_list = specific_path_list
        return self.load_all_battery_seq(
            path_list=file_list,
            nominal_capacity=self.nominal_capacity,
            mode=mode
        )


class MITdata(DF):
    def __init__(self, root='../data/MIT data', args=None):
        super(MITdata, self).__init__(args)
        self.root = root
        self.batchs = ['2017-05-12', '2017-06-30', '2018-04-12']
        if self.normalization:
            self.nominal_capacity = 1.1
        else:
            self.nominal_capacity = None

    def read_one_batch(self, batch):
        assert batch in [1, 2, 3], 'batch must be in {}'.format([1, 2, 3])
        root = os.path.join(self.root, self.batchs[batch - 1])
        file_list = os.listdir(root)
        path_list = []
        for file in file_list:
            file_name = os.path.join(root, file)
            path_list.append(file_name)
        return self.load_all_battery(path_list=path_list, nominal_capacity=self.nominal_capacity)

    def read_all(self, specific_path_list=None):
        if specific_path_list is None:
            file_list = []
            for batch in self.batchs:
                root = os.path.join(self.root, batch)
                files = os.listdir(root)
                for file in files:
                    path = os.path.join(root, file)
                    file_list.append(path)
            return self.load_all_battery(path_list=file_list, nominal_capacity=self.nominal_capacity)
        else:
            return self.load_all_battery(path_list=specific_path_list, nominal_capacity=self.nominal_capacity)

    def read_all_seq(self, specific_path_list=None, mode='train'):
        if specific_path_list is None:
            file_list = []
            for batch in self.batchs:
                root = os.path.join(self.root, batch)
                for file in os.listdir(root):
                    file_list.append(os.path.join(root, file))
        else:
            file_list = specific_path_list
        return self.load_all_battery_seq(
            path_list=file_list,
            nominal_capacity=self.nominal_capacity,
            mode=mode
        )


class TJUdata(DF):
    def __init__(self, root='../data/TJU data', args=None):
        super(TJUdata, self).__init__(args)
        self.root = root
        self.batchs = ['Dataset_1_NCA_battery', 'Dataset_2_NCM_battery', 'Dataset_3_NCM_NCA_battery']
        if self.normalization:
            self.nominal_capacities = [3.5, 3.5, 2.5]
        else:
            self.nominal_capacities = [None, None, None]

    def read_one_batch(self, batch):
        assert batch in [1, 2, 3], 'batch must be in {}'.format([1, 2, 3])
        root = os.path.join(self.root, self.batchs[batch])
        file_list = os.listdir(root)
        df = pd.DataFrame()
        path_list = []
        for file in file_list:
            file_name = os.path.join(root, file)
            path_list.append(file_name)
        return self.load_all_battery(path_list=path_list, nominal_capacity=self.nominal_capacities[batch])

    def read_all(self, specific_path_list):
        for i, batch in enumerate(self.batchs):
            if batch in specific_path_list[0]:
                normal_capacity = self.nominal_capacities[i]
                break
        return self.load_all_battery(path_list=specific_path_list, nominal_capacity=normal_capacity)

    def read_all_seq(self, specific_path_list, mode='train'):
        for i, batch in enumerate(self.batchs):
            if batch in specific_path_list[0]:
                nominal_capacity = self.nominal_capacities[i]
                break
        return self.load_all_battery_seq(
            path_list=specific_path_list,
            nominal_capacity=nominal_capacity,
            mode=mode
        )


class NASAdata(DF):
    def __init__(self, root='data/NASA data', args=None):
        super(NASAdata, self).__init__(args)
        self.root = root
        if self.normalization:
            self.nominal_capacity = 2.0
        else:
            self.nominal_capacity = None

    def read_all_seq(self, specific_path_list=None, mode='train'):
        if specific_path_list is None:
            file_list = [os.path.join(self.root, f) for f in os.listdir(self.root) if f.endswith('.csv')]
        else:
            file_list = specific_path_list
        return self.load_all_battery_seq(
            path_list=file_list,
            nominal_capacity=self.nominal_capacity,
            mode=mode
        )


class Oxforddata(DF):
    def __init__(self, root='data/Oxford data', args=None):
        super(Oxforddata, self).__init__(args)
        self.root = root
        if self.normalization:
            self.nominal_capacity = 0.74
        else:
            self.nominal_capacity = None

    def read_all_seq(self, specific_path_list=None, mode='train'):
        if specific_path_list is None:
            file_list = [os.path.join(self.root, f) for f in os.listdir(self.root) if f.endswith('.csv')]
        else:
            file_list = specific_path_list
        return self.load_all_battery_seq(
            path_list=file_list,
            nominal_capacity=self.nominal_capacity,
            mode=mode
        )


if __name__ == '__main__':
    import argparse


    def get_args():
        parser = argparse.ArgumentParser()
        parser.add_argument('--data', type=str, default='MIT', help='XJTU, HUST, MIT, TJU')
        parser.add_argument('--batch', type=int, default=1, help='1,2,3')
        parser.add_argument('--batch_size', type=int, default=256, help='batch size')
        parser.add_argument('--normalization_method', type=str, default='z-score', help='min-max,z-score')
        parser.add_argument('--log_dir', type=str, default='test.txt', help='log dir')
        return parser.parse_args()


    args = get_args()

    mit = MITdata(args=args)
    loader = mit.read_all()

    train_loader = loader['train']
    test_loader = loader['test']
    valid_loader = loader['valid']
    all_loader = loader['test_3']
    print('train_loader:', len(train_loader), 'test_loader:', len(test_loader),
          'valid_loader:', len(valid_loader), 'all_loader:', len(all_loader))

    for iter, (x1, x2, y1, y2) in enumerate(train_loader):
        print('x1 shape:', x1.shape)
        print('x2 shape:', x2.shape)
        print('y1 shape:', y1.shape)
        print('y2 shape:', y2.shape)
        print('y1 max:', y1.max())
        break