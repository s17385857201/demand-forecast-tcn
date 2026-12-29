# GitHub 上传说明

本目录已经按 GitHub 仓库的结构整理好（README、LICENSE、.gitignore、源码、数据、结果、文档）。

> 当前状态：已完成 `git init`、首次本地提交（commit `172ba1b`），并已成功推送到 GitHub：**https://github.com/s17385857201/demand-forecast-tcn**（`main` 分支）。本地 `origin` 已设置，`main` 已跟踪 `origin/main`。后续修改后执行 `git add .`、`git commit`、`git push` 即可同步。

## 1. 安装 Git

- Windows：下载 [Git for Windows](https://git-scm.com/download/win)，安装后在 PowerShell 中执行 `git --version` 验证。
- 或者在 PyCharm 中启用 Git：`File → Settings → Version Control → Git`，指定 `git.exe` 路径。当前机器可执行文件为 `C:\Program Files\Git\cmd\git.exe`。

## 2. 本地仓库状态（已完成）

本目录已在 `main` 分支完成首次提交，无需再执行 `git init`。可检查：

```bash
git status
git log --oneline -3
git remote -v
```

若后续修改了文件，再提交：

```bash
git add .
git commit -m "更新说明"
```

`.gitignore` 已排除 `.venv-libs/`（本机依赖联接）、`.tmp/`、`.wheels/`、`__pycache__/`、`outputs/logs/*.log` 等本机文件；数据、结果、图表和四件套文档会正常提交。

## 3. 远程仓库信息（已完成）

- 仓库：https://github.com/s17385857201/demand-forecast-tcn
- 分支：`main`
- `origin`：`https://github.com/s17385857201/demand-forecast-tcn.git`
- 首次成功推送：2026-12-28（`main -> main`，已设置 upstream）
- 后续更新：在项目目录执行 `git push` 即可。

如果要在另一台电脑重新克隆：

```bash
git clone https://github.com/s17385857201/demand-forecast-tcn.git
cd demand-forecast-tcn
```

## 4. 本次推送记录

```text
To https://github.com/s17385857201/demand-forecast-tcn.git
 * [new branch]      main -> main
branch 'main' set up to track 'origin/main'.
```

说明：首次推送时 Git Credential Manager 通过 GitHub 浏览器 OAuth 完成登录；没有在仓库中保存密码或令牌。

## 5. 常见问题

### 5.1 数据文件较大

`data/raw/energydata_complete.csv` 约 11 MB，`data/processed/model_data.csv.gz` 约十几 MB，均在 GitHub 单文件 100 MB 限制以内。如果希望减小仓库体积，可以只保留 `scripts/download_data.py`，把 `data/` 加入 `.gitignore`，让使用者自行下载。

### 5.2 推送被拒绝

如果远程仓库在创建时勾选了 README，先执行：

```bash
git pull --rebase origin main
git push -u origin main
```

### 5.3 认证失败

GitHub 不再支持账号密码推送，请使用 Personal Access Token（PAT）或 SSH Key。PyCharm 的 Git 配置中也可以保存令牌。

### 5.4 只想交压缩包

如果课程只要求提交压缩包，直接把整个 `demand-forecast-tcn/` 目录打包即可；`docs/` 中已包含程序、PPT、Word 报告和 AI 交互记录。

## 6. 建议的仓库简介

> 《生产运作管理》第6章需求预测课程大作业（TCN版）：PyTorch实现因果膨胀卷积+残差块的深度时序卷积网络，与移动平均、Holt-Winters、ARIMA、多元线性回归、随机森林进行5+1对比，并保留原BP-MLP作为浅层对照；数据为UCI Appliances（19,735×29）；含PyCharm工程、20页PPT、按课程论文模板排版的1.58万字双栏报告和AI交互记录。

## 7. 建议的 Topics

`demand-forecasting` `tcn` `temporal-convolutional-network` `pytorch` `time-series` `arima` `holt-winters` `random-forest` `xgboost` `operations-management` `pycharm` `uci`
