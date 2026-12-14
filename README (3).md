# AI CUP 2026 秋季賽－圍棋棋力預測（競賽二）

隊伍：TEAM_12316

本專案以授課教授提供的 GoRankResNet 與 SGFParseRankPrediction 為基礎，完成棋譜特徵擷取、模型訓練、驗證及預測。分類標籤依序為 D、C、B、A、1D、2D、3D、4D、5D、6D（對應 0–9）。

## 1. 執行環境

- Windows、Python 3.11、Jupyter Notebook
- NVIDIA CUDA GPU（實驗使用 RTX 3060 Ti 與 RTX 4060 Laptop GPU，8 GB VRAM）
- PyTorch CUDA 版本，須支援 `torch.amp.GradScaler`、`torch.autocast` 與 `torch.load(weights_only=...)`
- NumPy、Pandas、WebDataset、SGFMill、Matplotlib

建議建立獨立環境，在 PowerShell 執行：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install numpy pandas webdataset sgfmill matplotlib notebook ipykernel pyarrow numexpr bottleneck
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

上述 PyTorch 版本為建議相容配置，並非原始實驗的完整鎖定環境，尚未重新執行驗證。請依 NVIDIA 驅動程式調整 CUDA 版 PyTorch，確認最後一項輸出為 True。若教授提供的模組另有依賴，亦須安裝。

## 2. 專案目錄

```text
AICUP_NEW/
├── README.md
├── 競賽二.ipynb
├── fast_rank_extract.py
├── network.py                 # 教授提供，定義 GoRankResNet
├── utils.py                   # 教授提供，定義棋譜解析工具
├── training/
│   ├── train_D.csv
│   ├── train_C.csv
│   ├── train_B.csv
│   ├── train_A.csv
│   ├── train_1D.csv
│   ├── train_2D.csv
│   ├── train_3D.csv
│   ├── train_4D.csv
│   ├── train_5D.csv
│   └── train_6D.csv
├── rank_prediction_test_public.csv
└── rank_prediction_test_private.csv
```

資料集請由 AI CUP 2026 秋季賽競賽二官方平台取得。`network.py`、`utils.py` 及其相依檔案須向教授提供的原始專案取得；本 README 不包含這些檔案或資料集。測試檔亦可放在 `tests/`，但原 Notebook 部分初始化程式要求放在根目錄，建議統一放根目錄。

## 3. 資料處理

訓練 CSV 必須包含 `game_id`、`rank`、`sgf_content` 三個欄位，rank 必須與檔名一致。

在專案根目錄執行：

```powershell
# 小規模測試：每類取前 1000 局
python fast_rank_extract.py --base . --mode trial --workers 2
# 完整資料集
python fast_rank_extract.py --base . --mode full --workers 4
```

程式以固定隨機種子 42 打亂合併資料，trial 切分為 8000 局訓練及 2000 局驗證；full 在官方資料共 100 萬局時切分為 90 萬局訓練及 10 萬局驗證。每 1000 局儲存為一個 tar.gz 分片，輸出至 `rank-features-trial/` 或 `rank-features-full/` 的 train、val 子目錄。

每筆分片資料包含 `features.npy`（500 × 19 × 19）、`label.txt`、`rank_idx.txt`、`game_name.txt`。完成後產生 `_FINISHED.txt`。再次執行會驗證既有分片並補做缺少的分片；若發現損壞會停止，不會自動刪除舊檔。

注意：Notebook 後段另有隨機抽樣並輸出 `training_trial/` 的程式，但目前 `fast_rank_extract.py` 的 trial 模式實際讀取的是 `training/` 各檔前 1000 局，而非 `training_trial/`。重現時以擷取程式實際行為為準。

## 4. 模型訓練

```powershell
python -m notebook
```

開啟 `競賽二.ipynb`。將所有寫死的 `BASE_DIR` 改為自己的專案路徑（例如 `Path.cwd().resolve()`，並從專案根目錄啟動 Notebook）。不要直接 Run All：Notebook 包含多組獨立實驗，會重設變數及模型。

| 實驗 | MODE | EXPERIMENT | Batch Size | Learning Rate | Epoch |
|---|---|---|---:|---:|---:|
| 小規模 | trial | baseline | 32 | 0.001 | 1 |
| 第一次完整訓練 | full | baseline | 64 | 0.001 | 5 |
| 第二次完整訓練 | full | lr0005 | 32 | 0.0005 | 5 |

使用 Notebook 開頭的環境設定、參數設定、資料載入、模型初始化、訓練及繪圖程式區塊。先依第 3 節完成特徵擷取，即可跳過 Notebook 中寫死 full 模式的擷取區塊。第二次實驗可使用開頭共用訓練流程，設定上表參數；原 Notebook 後段亦有獨立的第二次訓練程式。兩次完整實驗皆從新模型開始訓練。另有載入第一次權重的微調準備區塊，並非第二次從頭訓練的必要步驟。

模型使用 AdamW、CrossEntropyLoss、AMP 混合精度及梯度縮放。每個 Epoch 後評估驗證準確率，保存最佳權重及檢查點。若繪圖區塊最後一行出現多餘的 `S`，請刪除該字元再執行。

輸出目錄：`rank-trained-models-{MODE}-{EXPERIMENT}/`。

| 檔案 | 說明 |
|---|---|
| best_model.pth | 最佳驗證準確率的模型權重 |
| last_checkpoint.pth | 完整訓練檢查點，含模型、最佳化器、梯度縮放器與進度 |
| history.csv | 每個 Epoch 的訓練及驗證準確率、損失與時間 |
| training_curves.png | 訓練及驗證曲線 |

續訓時使用產生該檢查點的原訓練區塊，維持相同模式、學習率及批次大小，設定 `RESUME_TRAINING=True`。不同區塊的檢查點欄位可能不同，不應混用。重新實驗前請備份既有輸出。

## 5. 預測與提交

執行 Notebook 的預測區塊，確認模型路徑指向所選實驗的 `best_model.pth`。輸入 Public、Private 測試 CSV，各 400 題，包含 `question_id` 與 `sgf_` 開頭的棋譜欄位。

每題解析有效棋譜，分批輸入模型，將 Softmax 機率加總，選擇累積機率最高的棋力等級。輸出 `submission_rank_full_baseline.csv` 或 `submission_rank_full_lr0005.csv`；第二次實驗專用預測區塊另會輸出 `submission_rank.csv`。

提交檔包含 `question_id,pred_rank` 兩欄，共 800 筆不重複題目，Public 與 Private 各 400 筆。正式提交前請確認欄位、題號及標籤正確。

## 6. 常見問題與重現限制

- CUDA 不可用：確認 NVIDIA 驅動、CUDA 版 PyTorch 及 Notebook 核心環境。
- GPU 記憶體不足：降低 Batch Size；參數變更後應重新訓練並另存結果。
- 缺少分片：重新執行對應模式的擷取指令；若分片損壞，先備份再處理。
- 損失值為 NaN：檢查輸入及模型輸出是否有限值，嘗試關閉 AMP 重新診斷；不要將 NaN 視為正常損失值。
- 固定種子不保證不同 GPU、套件版本及 CUDA 運算下的結果完全相同。

## 7. 資源來源與生成式 AI 揭露

- 模型架構及棋譜解析工具：授課教授提供的基礎程式碼。
- 資料集：AI CUP 2026 秋季賽競賽二官方資料。
- 使用 ChatGPT 協助整理 README 與競賽報告；其他程式開發階段的 AI 使用情況請由隊伍依實際情況補充。

公開程式碼前請確認教授提供之程式及競賽資料的分享授權，並確認下載連結及瀏覽權限有效。
