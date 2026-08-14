from dataloader.dataloader import XJTUdata
from Model.Mamba_Model import MambaPINN
import argparse
import os

os.environ['CUDA_VISIBLE_DEVICES'] = '0'


def load_data(args, small_sample=None):
    root = 'data/XJTU data'
    data = XJTUdata(root=root, args=args)
    train_list, test_list = [], []
    files = os.listdir(root)
    for file in files:
        if args.batch in file:
            if '4' in file or '8' in file:
                test_list.append(os.path.join(root, file))
            else:
                train_list.append(os.path.join(root, file))

    train_list = sorted(train_list)
    test_list = sorted(test_list)

    if small_sample is not None:
        train_list = train_list[:small_sample]

    train_loader = data.read_all_seq(specific_path_list=train_list, mode='train')
    test_loader = data.read_all_seq(specific_path_list=test_list, mode='test')

    if train_loader['train'] is None or test_loader['test'] is None:
        raise ValueError(
            'Data loading failed: train/test loader is None. '
            'Check data root and batch name.'
        )

    return {
        'train': train_loader['train'],
        'valid': train_loader['valid'],
        'test': test_loader['test']
    }


def main():
    args = get_args()
    batchs = ['2C', '3C', 'R2.5', 'R3', 'RW', 'satellite']
    for i in range(6):
        batch = batchs[i]
        setattr(args, 'batch', batch)
        for e in range(1):
            save_folder = 'results/Mamba_XJTU/' + str(i) + '-' + str(i) + '/Experiment' + str(e + 1)
            if not os.path.exists(save_folder):
                os.makedirs(save_folder)
            setattr(args, "save_folder", save_folder)
            setattr(args, "log_dir", 'logging.txt')

            dataloader = load_data(args)
            model = MambaPINN(args)
            model.Train(
                trainloader=dataloader['train'],
                validloader=dataloader['valid'],
                testloader=dataloader['test']
            )


def small_sample():
    args = get_args()
    batchs = ['2C', '3C', 'R2.5', 'R3', 'RW', 'satellite']
    for n in [1, 2, 3, 4]:
        for i in range(6):
            batch = batchs[i]
            setattr(args, 'batch', batch)
            setattr(args, 'batch_size', 128)
            setattr(args, 'alpha', 0.5)
            setattr(args, 'beta', 10)
            for e in range(1):
                save_folder = f'results/Mamba_XJTU (small sample {n})/{i}-{i}/Experiment{e + 1}'
                if not os.path.exists(save_folder):
                    os.makedirs(save_folder)
                setattr(args, "save_folder", save_folder)
                setattr(args, "log_dir", 'logging.txt')
                dataloader = load_data(args, small_sample=n)
                model = MambaPINN(args)
                model.Train(
                    trainloader=dataloader['train'],
                    validloader=dataloader['valid'],
                    testloader=dataloader['test']
                )


def get_args():
    parser = argparse.ArgumentParser('PhysMambaSOH for XJTU dataset')
    parser.add_argument('--data', type=str, default='XJTU')
    parser.add_argument('--batch', type=str, default='2C',
                        choices=['2C', '3C', 'R2.5', 'R3', 'RW', 'satellite'])
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--normalization_method', type=str, default='min-max')

    parser.add_argument('--epochs', type=int, default=300)
    parser.add_argument('--early_stop', type=int, default=50)
    parser.add_argument('--warmup_epochs', type=int, default=30)
    parser.add_argument('--warmup_lr', type=float, default=0.001)
    parser.add_argument('--lr', type=float, default=0.005)
    parser.add_argument('--final_lr', type=float, default=0.0001)
    parser.add_argument('--lr_F', type=float, default=0.0005)

    parser.add_argument('--F_layers_num', type=int, default=3)
    parser.add_argument('--F_hidden_dim', type=int, default=60)

    parser.add_argument('--alpha', type=float, default=0.3,
                        help='dynamics/PDE loss weight')
    parser.add_argument('--beta', type=float, default=0.05,
                        help='physics loss weight')
    parser.add_argument('--gamma', type=float, default=0.1,
                        help='smoothness weight (within physics loss)')
    parser.add_argument('--lam', type=float, default=0.1,
                        help='consistency loss weight (u_d vs u_p)')

    parser.add_argument('--mamba_d_model', type=int, default=64)
    parser.add_argument('--feat_hidden_dim', type=int, default=128)
    parser.add_argument('--feat_dropout', type=float, default=0.1)
    parser.add_argument('--mamba_layers', type=int, default=3)
    parser.add_argument('--mamba_d_state', type=int, default=32)
    parser.add_argument('--mamba_expand', type=int, default=2)
    parser.add_argument('--mamba_conv_kernel', type=int, default=4)
    parser.add_argument('--physics_warmup_epochs', type=int, default=50,
                        help='epochs with physics losses disabled')

    parser.add_argument('--log_dir', type=str, default='logging.txt')
    parser.add_argument('--save_folder', type=str, default='results/Mamba_XJTU')
    return parser.parse_args()


if __name__ == '__main__':
    main()
