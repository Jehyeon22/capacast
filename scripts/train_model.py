"""명령어에 들어가는 모델을 만든다. 시험 점수를 낸 모델과 같게 09-05까지의 기록으로 학습한다."""

from capacast.data import VALID_END, load_all_vms
from capacast.model import save_models, train

if __name__ == "__main__":
    save_models(train(load_all_vms(), VALID_END))
    print("저장 완료: src/capacast/models/")
