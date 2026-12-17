from check_bird import is_a_bird
import pytest
from pathlib import Path


def bird_test_cases(folder, expect):
    path = Path(folder)
    image_list = sorted(path.glob('*.jpg'))
    list_check = []
    for image in image_list:
        list_check.append((image, expect))
    return list_check

dataset_bird = bird_test_cases('images/bird', True) + bird_test_cases('images/not_bird', False)
names = []
for name_path, _ in dataset_bird:
    names.append(name_path.name)

@pytest.mark.parametrize('path, expect', dataset_bird, ids=names)
def test_bird(path, expect):
    assert expect == is_a_bird(path)
