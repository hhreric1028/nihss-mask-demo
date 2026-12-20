# NIHSS × MRI 病灶定位示範

在本機輸入 NIHSS 子項分數，切換神經解剖定位、資料驅動模擬與融合結果。上排顯示未疊色的影像，下排顯示同一切面的定位結果。拖動切片滑桿時，兩排會同步更新。

**僅供研究展示。** 色彩代表模擬的相對定位分數，不能解讀為病灶機率或臨床嚴重度。MRI 僅用於對照，未參與預測。

## 在 Windows 啟動

這個儲存庫包含網頁和本機 Python 服務。執行前需要另外備妥研究專案與環境。

- `MRI_project_v4/hybrid_lesion_prediction` 提供模型、分數編碼、標準空間設定與定位介面。
- 同一上層目錄下的 `MRI_project_v3/NIHSS_Mapping_M1` 提供規則引擎、圖譜及標準腦圖。確認 v4 的 `rerun/paths.py` 中 `M1_ROOT`、`M1_PYTHON` 指向正確的專案及規則引擎環境。
- 主程式沿用 v4 的 `MRI_DWI` Python 環境，需含 PyTorch、NumPy、NiBabel、SimpleITK 及研究專案所需套件。

在儲存庫目錄開啟 PowerShell，使用原本的桌面專案與 Anaconda 路徑時直接執行

```powershell
.\start.ps1
```

瀏覽器會開啟 [本機示範頁面](http://127.0.0.1:8765/)。若環境路徑不同或連接埠已被使用，可以指定參數。

```powershell
.\start.ps1 -Project 'D:\MRI_project_v4\hybrid_lesion_prediction' -Python 'D:\anaconda3\envs\MRI_DWI\python.exe' -Port 8766
```

請保持終端機開啟，結束時按 Ctrl+C。頁面需要本機 API，直接開啟 HTML 檔無法執行模擬。

## 影像與資料

預設範例由程式在標準腦圖上合成。可選取去識別化的單一 3D NIfTI 影像（`.nii` 或 `.nii.gz`），確認 NIHSS 分數後按「執行模擬」。影像由本機服務在記憶體中處理。Reset 會清除目前載入的影像並回到預設範例。

影像會對齊至 MNI152 2 mm 網格。未標示為 MNI 的影像會先進行初步仿射配準，需另行核對解剖位置。配準流程僅用合成資料測試過。

請勿提交患者資料、匯出結果、權重或認證資訊。此儲存庫未包含這些資料，也未部署公開網站。
