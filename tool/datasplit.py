import os
import random

if __name__ == "__main__":
    random.seed(20000701)
    file_path = r"/AdditionModality/data/BraTS2023/Data_Single_Label"
    target_path = r"/AdditionModality/Seg/data/BraTS2023"
    split_ratio = [0.8,0.1,0.1]

    train_path = os.path.join(target_path, "train.txt")
    valid_path = os.path.join(target_path, "valid.txt")
    test_path = os.path.join(target_path, "test.txt")

    file_list = sorted(os.listdir(file_path))
    random.shuffle(file_list)
    file_len = len(file_list)

    train_list = file_list[:round(split_ratio[0]*file_len)]
    valid_list = file_list[round(split_ratio[0]*file_len):round((split_ratio[0]+split_ratio[1])*file_len)]
    test_list = file_list[round((split_ratio[0]+split_ratio[1])*file_len):]

    with open(train_path,'w') as train_file:
        for i in range(len(train_list)):
            train_file.write(os.path.join(file_path,train_list[i])+'\n')

    with open(valid_path,'w') as valid_file:
        for i in range(len(valid_list)):
            valid_file.write(os.path.join(file_path,valid_list[i])+'\n')

    with open(test_path,'w') as test_file:
        for i in range(len(test_list)):
            test_file.write(os.path.join(file_path,test_list[i])+'\n')