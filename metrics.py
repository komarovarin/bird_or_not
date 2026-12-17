from check_bird import is_a_bird
from test_bird_or_not import dataset_bird

TP = 0
FP = 0
FN = 0
TN = 0

for path, expect in dataset_bird:
    result_model = is_a_bird(path)
    if result_model == True:
        if expect == result_model:
            TP += 1
        else:
            FP += 1
    else:
        if expect == result_model:
            TN += 1
        else:
            FN += 1
print(f'TP={TP}, FP={FP}, TN={TN}, FN={FN}')

if TP + FP == 0:
    precision = None
    print('precision is not defined')
else:
    precision = TP / (TP + FP)
if TP + FN == 0:
    recall = None
    print('recall is not defined')
else:
    recall = TP / (TP + FN)
print(f'Precision={precision}, Recall={recall}')
