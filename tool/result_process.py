import os
import shutil

if __name__ == "__main__":
    result_path = r"C:\Users\HLX\Desktop\CrossSeg\experiments\CrossSeg_BraTS2024_64_4_64_2_300_0.0001_Softmax_4Cls\result"
    result_list = os.listdir(result_path)
    target_path = r"C:\Users\HLX\Desktop\CrossSeg\experiments\CrossSeg_BraTS2024_64_4_64_2_300_0.0001_Softmax_4Cls\result_process"
    for i in range(len(result_list)):
        print(result_list[i])
        result_token = result_list[i].split("_")[0]
        print(result_token)
        target_dir = os.path.join(target_path,result_token)
        if not os.path.exists(target_dir):
            os.makedirs(target_dir)
        shutil.copy(
            os.path.join(result_path,result_list[i]),
            os.path.join(target_dir,result_list[i])
        )