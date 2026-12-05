# 실험 기록

배포 Train 1,296쌍과 Validation 164쌍으로 모델을 비교했습니다. 검증 화자는 학습 화자와 달랐고, 검증의 잡음 출처·코드 61개는 학습셋에도 있었습니다. 일반화를 보기 위해 배포 검증에 없던 잡음 코드 27개로 검증 화자의 별도 평가 음성 108개를 만들었습니다. 0·5·10·15 dB에 각각 27개를 배정했습니다.

| 실험 | 결과 |
| --- | --- |
| 초기 마스크 CNN | 배포 검증 PESQ-WB 1.7322. 기존 노트북과 가중치를 [보관](archive/cnn)했습니다. |
| FastEnhancer 혼합과 보정 | MP-SENet과 80:20으로 혼합하면 배포 검증 3.2113. 보정 CNN을 추가하면 3.2112. |
| 잡음 재혼합 | 잡음 분리 평가에서 보정 CNN의 점수는 3.1743 → 3.1795. 같은 평가의 미보정 혼합은 3.1882. |
| 두 번째 모델 비교 | 잡음 분리 평가에서 ZipEnhancer 단독 3.1572, FRCRN 단독 2.7876. MP-SENet과 80:20으로 혼합하면 각각 3.2268, 3.2151. |
| 외부 잡음 미세조정 | MP-SENet의 크기·위상 복원부를 2 epoch 학습. ZipEnhancer 혼합의 잡음 분리 점수는 배포 잡음 학습 3.2164, ESC-50 학습 3.2173. |

ZipEnhancer 혼합은 기존 FastEnhancer 혼합보다 잡음 분리 평가 108개 중 88개에서 앞섰습니다. 물소리는 2.8735 → 2.9403, 바람은 3.0133 → 3.0464로 올랐습니다. 배포 검증 결과도 같은 방향이어서 최종 제출 설정으로 선택했습니다. [조건별 집계](results)

## 재현 자료

- 초기 CNN 노트북은 `archive/cnn/`에 있습니다. 노트북의 `LOCAL_FOLDER`에 배포 데이터 루트를 지정합니다.
- 이전 FastEnhancer 추론은 `requirements-legacy.txt`를 설치한 뒤 `python infer.py --config configs/fastenhancer_refined.json`으로 실행합니다. [이전 검증 기록](archive/fastenhancer_validation)
- ZipEnhancer 모델은 ModelScope 코드 커밋 `e71057cacf6b9f977e20f41e6d767b4ad1557171`의 추론 부분을 사용했습니다. 외부 잡음 실험은 ESC-50의 fold 1–4로 학습하고 fold 5로 평가했습니다. [ModelScope 구현](https://github.com/modelscope/modelscope/tree/e71057cacf6b9f977e20f41e6d767b4ad1557171/modelscope/models/audio/ans) · [ESC-50](https://github.com/karolpiczak/ESC-50)
