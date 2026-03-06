import argparse

parser = argparse.ArgumentParser(description='Hyper-parameters management')

# Hardware options
parser.add_argument('--gpu_id', type=list,default=[0], help='use cpu only')
parser.add_argument('--seed', type=int, default=2021, help='random seed')

# data in/out and dataset
parser.add_argument('--train_path',default = r'C:\Users\HLX\Desktop\Addition Modality\Seg\data\BraTS2023\train.txt',help='Trainset txt path')
parser.add_argument('--valid_path',default = r'C:\Users\HLX\Desktop\Addition Modality\Seg\data\BraTS2023\valid.txt',help='Validset txt path')
parser.add_argument('--test_path',default = r'C:\Users\HLX\Desktop\Addition Modality\Seg\data\BraTS2023\test.txt',help='Testset txt path')

# train
parser.add_argument('--feature_channel', type=list, default=32)
parser.add_argument('--num_layer', type=list, default=4)
parser.add_argument('--crop_size', type=list, default=96)
parser.add_argument('--batch_size', type=list, default=1,help='batch size of trainset')
parser.add_argument('--epochs', type=int, default=200, metavar='N',help='number of epochs to train (default: 200)')
parser.add_argument('--lr', type=float, default=0.0001, metavar='LR',help='learning rate (default: 0.0001)')

parser.add_argument('--early-stop', default=20, type=int, help='early stopping (default: 30)')
# test
parser.add_argument('--test_cut_size', type=int, default=64, help='size of sliding window')
parser.add_argument('--test_cut_stride', type=int, default=64, help='stride of sliding window')
args = parser.parse_args()

