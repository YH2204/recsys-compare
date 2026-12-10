# 추천 알고리즘 방식 비교: 인기도 · 협업 필터링(ALS) · 콘텐츠 기반

MovieLens-1M 평점 기록만 주어졌을 때 세 방식 중 어느 것이 다음에 볼 영화 10편을 가장 정확하면서도 다양하게 추천하는지 같은 조건에서 비교합니다.

- 보고서: [`report/REPORT.md`](report/REPORT.md) (제출본은 `report/REPORT.pdf`)
- 비교 방식: ① 인기도 기반, ② 협업 필터링 (암시적 피드백 ALS), ③ 콘텐츠 기반 (장르 TF-IDF). 바닥 기준선으로 무작위 추천도 함께 돌립니다.
- 지표: NDCG@10, Recall@10, Intra-List Diversity, Catalog Coverage, Novelty, 콜드스타트 NDCG@10, 학습 시간, 추천 지연

외부 추천 라이브러리를 쓰지 않았습니다. 세 방식 모두 `numpy`/`scipy`로 직접 구현했습니다.

## 실행 환경

- Python 3.10 이상 (작성자 확인: Python 3.13, Linux x86_64, CPU 2코어, GPU 없음)
- 필요한 패키지: `numpy`, `scipy`, `pandas`, `matplotlib`

## 실행 방법

```bash
# 1. 저장소 받기
git clone <이 저장소 URL>
cd recsys-compare

# 2. 패키지 설치 (가상환경 권장)
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 3. 데이터 받기 → data/ml-1m/ 에 ratings.dat, movies.dat 가 생김
python scripts/download_data.py

# 4. 실험 (튜닝 + 5회 반복 평가 + 유의성 검정)
python -m src.experiment --data-dir data/ml-1m --out results --seeds 5

# 5. 해석용 보조 분석 (장르 조합 수, 인기 집중도, 콘텐츠 기반 변형 실험)
python -m src.analysis --data-dir data/ml-1m --results results

# 6. 그래프
python -m src.plots --results results --out report/figures
```

macOS/Linux에서는 3~6단계를 `./run_all.sh` 한 줄로 실행할 수 있습니다. 실행 로그도 `results/run_log.txt`에 저장됩니다.

CPU 2코어 기준으로 전체 실행은 약 12분 걸립니다. 대부분은 ALS 튜닝 시간입니다. 동작만 빨리 확인하려면 아래처럼 실행하세요.

```bash
python scripts/make_mock_data.py --out data/mock          # 같은 형식의 작은 모의 데이터
python -m src.experiment --data-dir data/mock --out results_mock --quick --seeds 2
```

### 데이터에 대해

MovieLens-1M(평점 1,000,209건, 사용자 6,040명, 영화 3,706편)은 GroupLens 연구실(미네소타 대학교)이 배포합니다. 배포 조건상 재배포가 허용되지 않아 저장소에는 데이터를 넣지 않았습니다. 대신 데이터를 받는 스크립트(`scripts/download_data.py`)를 올렸습니다. 브라우저나 네트워크가 다운로드를 막으면 https://grouplens.org/datasets/movielens/1m/ 에서 `ml-1m.zip`을 직접 받아 `data/` 폴더에 넣고 스크립트를 다시 실행하세요. 그러면 압축만 풉니다.

## 결과 파일

| 파일 | 내용 |
|---|---|
| `results/summary.csv` | 방식별 지표의 5회 평균과 표준편차 |
| `results/runs.csv` | 시드별 원래 숫자 |
| `results/tuning.csv` | 검증 구간에서 시도한 모든 설정과 점수 |
| `results/significance.csv` | 사용자별 NDCG@10 Wilcoxon 부호순위 검정 (전체 / 콜드스타트) |
| `results/per_user_ndcg.npz` | 사용자별 NDCG@10 (5회 평균) |
| `results/sample_recs.txt` | 한 사용자에 대한 방식별 추천 목록 예시 |
| `results/config.json` | 데이터 통계, 고른 하이퍼파라미터 |
| `results/analysis.json` | 해석용 보조 분석 결과 |
| `results/run_log.txt` | 실행 로그 |
| `results_history/` | ALS 튜닝 범위를 넓히기 전 결과와 범위 바깥 점검 기록 (보고서 3절) |
| `report/figures/*.png` | 보고서 그래프 |

같은 시드(0~4)로 실행하면 정확도·다양성·커버리지·참신성 숫자가 그대로 다시 나옵니다. 시간 측정값은 기기에 따라 달라집니다.

## 코드 구조

```
src/
  data.py        데이터 읽기, 평점 4점 이상 → 긍정 피드백, 전역 시간순 80/20 분할 (+학습 끝 10% 검증)
  models.py      Random / Popularity / ALS / Content, 공통 recommend() (이미 본 것 제외, 상위 10개)
  metrics.py     NDCG@10, Recall@10, ILD, Coverage, Novelty
  experiment.py  튜닝 → 5회 반복 → 검정 → results/ 저장
  analysis.py    결과 해석용 보조 분석
  plots.py       그래프
scripts/
  download_data.py   MovieLens-1M 받기
  make_mock_data.py  동작 확인용 모의 데이터
```
