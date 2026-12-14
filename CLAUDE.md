# 컴퓨터융합응용 텀프로젝트 — Assay Text Embeddings for Zero-Shot Bioactivity Prediction

## 이 문서의 목적

이 레포에서 작업할 때 지켜야 할 설계와 제약을 정리한 문서. 코드를 짜기 전에 "핵심 규칙" 섹션을 먼저 확인할 것.

---

## 1. 프로젝트 개요

### 기반 논문

```
Schuh MG, Boldini D, Sieber SA.
"Synergizing Chemical Structures and Bioassay Descriptions for
 Enhanced Molecular Property Prediction in Drug Discovery."
J. Chem. Inf. Model. 2024, 64(12), 4640.
(arXiv:2401.04478 — "TwinBooster: Synergising Large Language Models with
 Barlow Twins and Gradient Boosting for Enhanced Molecular Property Prediction")
```

### 핵심 질문

> 처음 보는 assay에 대해, assay 설명 텍스트를 더하면 활성 예측이 나아지는가?

분자 구조만 쓰는 모델 대비, assay 설명 텍스트 임베딩을 붙였을 때의 성능 차이를 측정. 주 비교는 단어 빈도 기반 표현(TF-IDF) vs 문맥 기반 사전학습 표현(BioBERT)이고, 분자 구조만 쓰는 `ecfp`는 기준선.

### 논문과의 관계

논문 전체를 재현하지 않음. 논문의 ablation(`ECFP + 사전학습 LM`, ΔPR AUC 20.41%)에서 착안해, 텍스트 임베딩 종류를 바꿔가며 비교하는 것이 이 프로젝트의 범위. 데이터와 분할 방식이 다르므로 논문 수치와 직접 비교하지 않음.

제외한 것과 근거:

| 제외 | 근거 |
|---|---|
| DeBERTa fine-tune (PubChemDeBERTa) | 14GB GPU로 15시간 필요. CPU 불가 |
| Barlow Twins 정렬 | 논문 자체 ablation 기여 +0.43 (전체의 약 2%) |
| FS-Mol 벤치마크 | 수령·파싱에만 며칠. ChEMBL 직접 구성이 빠름 |

발표에서 "왜 Barlow Twins를 안 했나" 질문이 나오면: 2주와 CPU라는 범위 때문에 제외했고, 텍스트 임베딩 비교에 집중했다고 답할 것. 논문에서 Barlow Twins의 향상(+0.43%p)은 작지만 통계적으로 유의하므로 "효과가 없어서"라고 말하지 말 것.

---

## 2. 제약 조건

- 기간 2주
- 팀 2~3명
- **CPU 전용 노트북.** GPU 없음. 모델 학습이 필요한 작업은 전부 설계에서 제외
- 최종 산출물은 슬라이드 정확히 6장 (Title / Project task / Data / Model / Results / Discussion)

사전학습 모델은 전부 **추론(`.encode()`)만** 사용. fine-tune 없음.

---

## 3. 핵심 규칙 — 여기 틀리면 결과 전체가 무효

1. **분할은 assay 단위.** 분자 단위로 나누면 zero-shot 설정이 깨짐. 테스트 assay는 학습에 단 한 번도 등장하지 않아야 함. **설명 텍스트가 같은 assay들은 한 그룹으로 묶어 학습·테스트 중 한쪽에만 배정** ("Inhibition of CDK2"처럼 동일한 설명의 assay가 여러 개 있음)
2. **3조건 하이퍼파라미터 동일.** 조건별로 튜닝하면 비교 자체가 성립하지 않음
3. **assay 내 양 클래스 공존 확인.** 전부 active이거나 전부 inactive인 assay는 PR AUC 계산이 불가. 데이터 구성 단계에서 걸러낼 것
4. **임베딩은 차원 축소 없이 원본 사용.** TF-IDF는 단어 수만큼, BioBERT는 768차원 그대로. 압축하면 BioBERT의 정보가 손실됨. 두 조건의 차원이 다르다는 점은 발표에서 언급할 것
5. **TF-IDF는 학습 assay로만 fit.** 분할 시드마다 새로 fit하고 테스트 assay에는 `transform`만 적용. 전체 assay로 fit하면 테스트 정보가 새어 zero-shot 설정이 깨짐

---

## 4. 데이터

### 출처

ChEMBL. `chembl_webresource_client`(pip)로 수집. SQLite 덤프는 30GB 이상이라 타깃 범위를 제한하고 웹 클라이언트를 쓰는 쪽이 유리.

### 수집 범위

- 사람 kinase 12개: EGFR, JAK2, VEGFR2, BRAF, MET, p38α, SRC, ABL1, GSK3B, Aurora A, CDK2, LCK
- IC50, 결합 실험(`assay_type = B`), pChEMBL 값이 있는 것만. 2026-12-14 조회 기준 약 8만 7천 행
- 필드: `molecule_chembl_id`, `canonical_smiles`, `assay_chembl_id`, `target_chembl_id`, `pchembl_value`, `standard_type`, `standard_units`
- assay 설명: 고유 `assay_chembl_id` → `description` 매핑

### 라벨 정의

FS-Mol(기반 논문이 쓴 벤치마크) 방식. **assay마다 pChEMBL 중앙값을 기준으로, 초과하면 active, 이하면 inactive.** 중앙값이 5~7을 벗어난 assay는 5.0을 기준으로 사용. 이후 변경 금지. 발표 Data 슬라이드에 기준을 한 줄 명시할 것.

### 데이터 게이트 — 통과 못 하면 타깃 범위를 넓히고 재수집

| 게이트 | 기준 | 이유 |
|---|---|---|
| 고유 assay 설명 수 | ≥ 100 | 80:20 분할 시 테스트 assay 20개 이상 확보 |
| assay당 분자 수 중앙값 | ≥ 20 | 적으면 assay별 PR AUC가 요동침 |
| assay 내 active 비율 | 30~70%인 assay만 유지 (FS-Mol 기준) | 한쪽으로 쏠린 assay는 PR AUC가 무의미하고, 단일 클래스면 계산 불가 |

분자가 20개 미만인 assay는 제외 (FS-Mol은 32개지만, 그러면 assay가 절반 넘게 줄어 20개로 완화).

### 정제

- RDKit으로 SMILES 파싱 실패분 제거
- 동일 (분자, assay) 쌍 중복은 pChEMBL 중앙값으로 병합

---

## 5. 모델

### 입력 구성

```
분자 쪽:  SMILES → RDKit → ECFP4 1024bit  (radius=2)
assay 쪽: description → 텍스트 임베딩
결합:     np.concatenate([ecfp, assay_emb])
분류기:   LightGBM
```

### 비교할 3조건

| 조건 | 입력 | 역할 |
|---|---|---|
| `ecfp` | ECFP only | 기준선 |
| `ecfp+tfidf` | ECFP + TF-IDF(단어 수) | 단어 빈도 기반 |
| `ecfp+biobert` | ECFP + BioBERT(768) | 문맥 기반, 생의학 도메인 사전학습 |

### 임베딩 모델

- TF-IDF: `sklearn.feature_extraction.text.TfidfVectorizer`
- BioBERT: `dmis-lab/biobert-base-cased-v1.2` (대안: PubMedBERT). mean pooling. 512토큰이 넘는 설명은 자르지 말고 조각으로 나눠 임베딩한 뒤 토큰 수로 가중 평균. 토크나이저는 `do_lower_case=False` 필수 (기본값이 소문자 변환이라 LCK와 Lck를 구분하지 못함)

assay 설명 수백~수천 개 수준이면 CPU에서 수 분 내 완료.

### LightGBM 설정 (3조건 공통, 변경 금지)

```python
LGBMClassifier(
    n_estimators=500,
    learning_rate=0.05,
    num_leaves=31,
    random_state=42,
    n_jobs=-1,
)
```

---

## 6. 평가

- **assay 단위 80:20 분할.** 분할 시드 5개로 반복
- 테스트 assay **각각에 대해** PR AUC 계산 → 테스트 assay 전체 평균
- **ΔPR AUC** = PR AUC − (그 assay의 active 비율). 논문과 같은 정의로, 무작위보다 얼마나 나은지를 나타냄
- **텍스트 추가 효과** = (텍스트 조건의 ΔPR AUC) − (`ecfp`의 ΔPR AUC). 핵심 질문에 답하는 헤드라인 숫자
- 표에 시드 간 표준편차를 에러바로 포함
- PR AUC의 무작위 기준선은 이론상 해당 assay의 active 비율이지만, assay가 작아 실제 무작위 점수는 약 0.051 더 높음. ΔPR AUC 절대값 해석 시 참고 (조건 간 차이에는 영향 없음)

### 그림 2장

1. **임베딩 2D 투영** — PCA, t-SNE, UMAP을 모두 그려보고 가장 잘 읽히는 하나를 발표에 사용. TF-IDF와 BioBERT에는 같은 방법을 적용하고, 그림만으로 성능을 주장하지 않을 것. train/test 또는 assay 유형별로 색 구분
2. **유사도–성능 산점도** — x축: 테스트 assay와 가장 가까운 학습 assay의 코사인 유사도 / y축: 그 테스트 assay의 PR AUC

2번이 Discussion의 핵심. 우상향이면 "비슷한 assay가 학습셋에 있을 때만 전이가 된다"는 결론. 평평하면 텍스트가 기여하지 않은 원인 분석이 됨. 어느 쪽이 나와도 발표가 성립.

---

## 7. 레포 구조와 데이터 계약

```
.
├── CLAUDE.md
├── requirements.txt
├── data/
│   ├── raw/          # ChEMBL 원본 (git 제외)
│   └── processed/    # 가공 산출물 (git 제외)
├── src/
│   ├── 01_fetch_chembl.py
│   ├── 02_build_dataset.py
│   ├── 03_featurize_mol.py
│   ├── 04_embed_assay.py
│   ├── 05_train_eval.py
│   └── 06_figures.py
├── results/
└── figures/
```

### 산출물 스키마 — 병렬 작업의 인터페이스

팀원이 나눠 작업하려면 이 스키마를 먼저 고정해야 함. 고정해 두면 데이터 수집이 끝나기 전에도 더미 데이터로 나머지 코드를 짤 수 있음.

| 파일 | 내용 |
|---|---|
| `data/processed/dataset.parquet` | `molecule_chembl_id`, `canonical_smiles`, `assay_chembl_id`, `target_chembl_id`, `pchembl_value`, `label` |
| `data/processed/assay_text.parquet` | `assay_chembl_id`, `description` |
| `data/processed/ecfp.npy` | `(N_mol, 1024)` uint8 |
| `data/processed/mol_index.json` | `molecule_chembl_id` 순서 리스트 |
| `data/processed/emb_biobert.npy` | `(N_assay, 768)` float32 |
| `data/processed/assay_index.json` | `assay_chembl_id` 순서 리스트 |
| `results/metrics.csv` | `condition`, `seed`, `assay_chembl_id`, `pr_auc`, `n_mol`, `active_ratio` |

`*_index.json`이 행 순서의 단일 기준. 배열 인덱싱은 전부 이걸 거쳐야 함.

TF-IDF 임베딩은 시드마다 달라지므로 파일로 저장하지 않고 `05_train_eval.py`에서 생성.

---

## 8. 작업 순서

### 0단계 — 데이터 확보 (최우선)

나머지 단계는 코드만 돌리면 되지만 여기서 막히면 주제를 갈아야 함. 가장 먼저 끝낼 것.

- [x] `01_fetch_chembl.py` — 타깃 선정, activity 수집, assay 설명 수집
- [x] `02_build_dataset.py` — 정제, 라벨링, **게이트 3개 리포트 출력**
- [x] 게이트 통과 확인. 실패 시 타깃 범위 확대 후 재시도

### 1단계 — 분자 표현

- [x] `03_featurize_mol.py` — SMILES 파싱, 중복 병합, ECFP4 1024bit

### 2단계 — assay 텍스트 임베딩

- [x] `04_embed_assay.py` — BioBERT 임베딩 생성

### 3단계 — 학습·평가

- [x] `05_train_eval.py` — assay 단위 80:20 분할(시드 5개) × 3조건, 시드별 TF-IDF fit → `metrics.csv`

### 4단계 — 그림

- [ ] `06_figures.py` — 임베딩 2D 투영(PCA·t-SNE·UMAP), 유사도–성능 산점도

### 5단계 — 슬라이드 6장

| 슬라이드 | 내용 |
|---|---|
| 1. Title | Do Assay Text Embeddings Enable Zero-Shot Bioactivity Prediction? |
| 2. Project task | 측정값 없는 새 assay의 활성 예측 — 분자 구조만 vs assay 설명 추가 |
| 3. Data | ChEMBL, 타깃 N개 / 분자 M개 / 고유 assay K개, assay 단위 80:20, 라벨 기준 |
| 4. Model | ECFP 1024 + 텍스트 임베딩 concat → LightGBM. 사전학습 모델은 추론만 |
| 5. Results | PR AUC 표(3조건, 에러바) + 유사도–성능 산점도 + 임베딩 2D 투영 |
| 6. Discussion | 텍스트가 기여했나 / 어떤 임베딩이 왜 / 전이가 되는 조건 / 한계 |

---

## 9. 과제 요구조건 대응

| 가이드라인 힌트 | 충족 위치 |
|---|---|
| multi-view·multimodal 통합 | ECFP + assay 텍스트 concat |
| 사전학습 모델로 prior knowledge | BioBERT |
| 임베딩에 전통 ML 분류기 | LightGBM |
| 시각화·차원축소 | PCA / t-SNE / UMAP 중 선정 |

네 항목 전부 충족. Discussion 슬라이드에 한 줄로 정리해 둘 것.

---

## 10. 리스크와 대응

| 리스크 | 대응 |
|---|---|
| 게이트 통과 실패 | 타깃 범위 확대. 패밀리 하나 더 추가 |
| 텍스트 임베딩이 전혀 기여하지 않음 | 그 자체가 결과. 유사도–성능 산점도로 원인 제시 (assay 설명이 짧고 정형화돼 정보량이 적었을 가능성) |
| 테스트 assay 수가 적어 분산이 큼 | 분할 시드를 5개에서 10개로 늘림 |
| BioBERT 추론이 느림 | 고유 assay 설명만 임베딩. 중복 계산 금지 |

---

## 11. 환경

```
python >= 3.10

rdkit
chembl_webresource_client
pandas
numpy
scikit-learn
lightgbm
sentence-transformers
transformers
torch            # CPU 빌드
umap-learn
matplotlib
pyarrow
```

---

## 12. 참고문헌

```
[1] Schuh MG, Boldini D, Sieber SA. Synergizing Chemical Structures and
    Bioassay Descriptions for Enhanced Molecular Property Prediction in
    Drug Discovery. J. Chem. Inf. Model. 2024, 64(12), 4640.
    (arXiv:2401.04478)                                        ← 기반 논문

[2] Schoenmaker L, Sastrokarijo EG, Heitman LH, Beltman JB, Jespers W,
    van Westen GJP. Toward Assay-Aware Bioactivity Model(er)s: Getting a
    Grip on Biological Context. J. Chem. Inf. Model. 2025, 65(13),
    7013-7023. DOI: 10.1021/acs.jcim.5c00603 (PMID 40586820)

[3] Fan V, Barzilay R. AssayMatch: Learning to Select Data for Molecular
    Activity Models. arXiv:2511.16087, 2025.
```

[2]와 [3]은 "assay 임베딩이 유용하다는 후속 증거"로 Discussion에서 한 줄씩 인용. 특히 [2]는 assay 차이가 실제 측정값 분산의 원인임을 입증한 논문이라, 이 프로젝트의 문제 설정 근거로 쓰기 좋음.
