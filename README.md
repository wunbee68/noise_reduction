# 음성 잡음 제거 챌린지

2026 신호 및 시스템 2차 챌린지 5조 제출용입니다. **MP-SENet DNS 80%와 ZipEnhancer 16 kHz 20%**를 파형에서 혼합해 잡음이 섞인 음성을 복원합니다.

## 설치 및 실행

Python 3.12 환경에서 저장소 루트의 `input/`에 평가 WAV를 넣고 실행합니다.

```bash
python -m pip install -r requirements.txt
python infer.py
```

평가 입력은 **16 kHz 모노, 3초(48,000표본)**입니다. 출력은 `output/`에 입력과 같은 파일명과 표본 수의 PCM 16-bit WAV로 저장됩니다. 실행 시 저장소에 포함된 가중치를 사용합니다.

`--input-dir`와 `--output-dir`로 입출력 폴더를 지정할 수 있습니다. 기본 장치는 CUDA, Apple MPS, CPU 순으로 선택하며 `--device cpu`로 CPU를 지정할 수 있습니다.

## 모델 선택

두 모델은 정규화된 입력의 STFT 크기와 위상을 복원합니다. 각 결과를 역변환하고 입력 음량 스케일을 되돌린 뒤 80:20으로 섞습니다. 최종 설정에는 두 공개 사전학습 가중치를 사용했습니다.

| 모델 | 배포 검증 164개 | 잡음 분리 평가 108개 |
| --- | ---: | ---: |
| 잡음 입력 | 1.3947 | 1.2885 |
| 초기 마스크 CNN | 1.7322 | — |
| MP-SENet + FastEnhancer 80:20 | 3.2113 | 3.1882 |
| **MP-SENet + ZipEnhancer 80:20** | **3.2224** | **3.2268** |

배포 검증에서 잡음 입력 대비 **+1.8277**, 기존 FastEnhancer 혼합 대비 **+0.0110** 올랐습니다. 잡음 분리 평가에서는 각각 **+1.9383**, **+0.0386** 올랐습니다. 변화량은 반올림 전 점수로 계산했습니다.

점수는 파일별 PESQ-WB의 산술평균입니다. 잡음 분리 평가에는 배포 검증에 없던 잡음 코드 27개를 사용했습니다. 보정 CNN과 외부 잡음 미세조정의 결과는 [실험 기록](experiments/README.md)에 정리했습니다.

## 검증 재현

배포 데이터의 `train/`과 `validation/`을 담은 폴더를 `--data-root`로 지정합니다.

```bash
python -m pip install -r requirements-eval.txt
python evaluate.py --data-root ../deep_learning_noise_reduction_challenge
```

이미 복원한 WAV를 채점할 때는 `--predictions-dir`를 추가합니다. 파일별 점수와 평균은 `outputs/submission_validation/`에 저장됩니다.

## 주요 파일

| 파일 | 역할 |
| --- | --- |
| `infer.py`, `submission.json` | 제출 실행 명령, 가중치 경로와 혼합비 |
| `denoise/`, `weights/` | 모델 구현과 가중치 |
| `evaluate.py`, `experiments/` | 검증 도구, 실험 결과와 이전 기록 |

가중치 및 구현 출처는 [MP-SENet](https://github.com/yxlu-0102/MP-SENet/tree/89932cfe90d1dacb8e170e4a331d762462c21792)과 [ZipEnhancer](https://modelscope.cn/models/iic/speech_zipenhancer_ans_multiloss_16k_base)입니다. 사용한 구현과 라이선스는 각 모델 폴더에 있습니다.
