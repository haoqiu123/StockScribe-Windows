# StockScribe Windows

在自己的 NVIDIA 显卡上，把中文财经视频转成可搜索、可校对、可导出的字幕。

**[下载一键安装器](https://github.com/haoqiu123/StockScribe-Windows/releases/latest/download/StockScribe-Setup.cmd)**　·　[全部版本与 ZIP 下载](https://github.com/haoqiu123/StockScribe-Windows/releases/latest)　·　[问题反馈](https://github.com/haoqiu123/StockScribe-Windows/issues)

适用于 Windows 10 / 11 x64。默认使用中文、财经词典和 Whisper large-v3。语音识别在本机完成，无需 API 密钥。已在 RTX 4090 上测试，其他显卡的速度和显存需求会有差异。

## 安装与启动

1. 更新 NVIDIA 驱动，确认显卡支持 CUDA 12 和 FP16。建议预留至少 15 GB 可用空间。
2. 从 [Releases](https://github.com/haoqiu123/StockScribe-Windows/releases/latest) 下载 **StockScribe-Setup.cmd**，双击运行。安装器会校验下载包、准备 Python 3.12、GPU 运行库和 Node.js，检测显卡后打开网页。
3. 首次启动需要联网下载模型。请保持命令窗口打开，稍后再次使用时双击桌面的 **StockScribe Windows** 快捷方式。

安装器是可读的 Windows 命令脚本，未做代码签名。可在发布页下载 `SHA256SUMS.txt` 核对文件，也可以检查 [安装脚本模板](deploy/Setup.cmd.in) 和 [依赖安装过程](1-Install-GPU.bat)。

**想自行选择目录？** 下载发布页的 ZIP，完整解压到有写入权限的短路径，再双击 `1-Install-GPU.bat`。不要从压缩包中直接运行。源码 ZIP 已包含构建好的网页，同样可以安装。

| 操作 | 入口 |
| --- | --- |
| 打开工作台 | [127.0.0.1:8000](http://127.0.0.1:8000/) |
| 日常启动 | `2-Start-GPU.bat` |
| 重启空闲服务 | `3-Restart-GPU.bat` |
| 处理合集 | 右上角「合集处理」或 [批量页面](http://127.0.0.1:8000/batch/) |
| 停止 | 处理结束后在命令窗口按 Ctrl+C |

## 使用流程

- **单条视频**　上传本地音视频或粘贴获准处理的 YouTube 链接。程序优先使用可用字幕。若字幕缺失或只有零星注释，会尝试从音频识别。
- **中文财经**　支持自定义术语、逐词时间戳和基于上下文的同音词纠错。对于连续音频切点附近的可疑漏词，程序会用两个短窗口交叉检查。
- **校对**　按「待复核」定位疑点，回听数字、涨跌方向和公司名称，修改后保存。置信度不能代替人工核对，程序不保证固定的准确率。
- **导出**　支持 SRT、VTT、TXT、带时间戳 TXT 和 JSON，还可查看原始转录及质量记录。
- **合集**　导入播放列表，筛选并勾选视频，开始排队。可暂停、重试失败项和下载已完成字幕 ZIP。

## 数据与网络

服务默认只监听 `127.0.0.1:8000`。请勿把端口暴露给公网，也不要将含个人任务的整个安装目录上传到 GitHub。

| 内容 | 默认位置 |
| --- | --- |
| 一键安装目录 | `%LOCALAPPDATA%\StockScribe-Windows` |
| 任务、编辑记录与词典 | 安装目录下的 `data\` |
| 模型与运行库 | `model-cache\`、`.runtime\`、`.venv-gpu\` |
| 可选的 YouTube 连接及下载工具更新 | `%LOCALAPPDATA%\StockScribe\` 下按安装位置隔离 |

安装和首轮模型下载需要访问 GitHub、Python 软件源、Node.js 及 Hugging Face。链接任务会访问视频平台。遇到特定播放器解析失败时，程序会检查 yt-dlp 更新并重试。使用本地文件无需登录 YouTube。

### 可选的 YouTube 连接

只有你已有权限且获准处理的视频才适用。安装器不会替你安装扩展或连接账号。打开 [本机连接页面](http://127.0.0.1:8000/youtube-connect/)，按说明加载 [可审阅的 Chrome 扩展](deploy/chrome-youtube-connector) 并主动连接。扩展会将当前 YouTube 会话发送给本机服务，使用 Windows 用户密钥加密保存。每分钟同步默认关闭，仅在开启同步并保持连接页面打开时生效。建议使用独立的 Chrome 配置文件。停用时先在页面断开连接，再移除扩展。

不要在问题反馈中附上 Cookie、浏览器配置、原始日志、受限链接或私人字幕。平台限制、地区限制、账号权限和网络状况均可能影响下载。

## 常见问题

**网页打不开**　确认命令窗口仍开着，访问上面的本机地址。端口被占用时先确认占用程序。请避免同时运行不同版本。

**显卡检测失败或显存不足**　检查驱动和 Microsoft Visual C++ x64 运行库。关闭其他占显存的程序。显存不足会缩小批次，模型本身仍需足够显存。

**换版本或卸载**　先备份 `data\`，并在连接页面断开可选账号。更新可将新 ZIP 解压到新位置重新安装。卸载时可移除对应安装目录、桌面快捷方式和可选扩展。不要删除其他版本正在使用的数据。

## 开发与测试

后端位于 [backend/app](backend/app)，网页源码位于 [frontend/src](frontend/src)，合集与连接页位于 [frontend/public](frontend/public)。在 Windows PowerShell 中从仓库根目录执行以下命令。开发时重建网页需要带 npm 的 Node.js 24。

```powershell
.\1-Install-GPU.bat --check-only
.\.venv-gpu\Scripts\python.exe -m unittest discover -s tests -q
.\.runtime\node\node.exe --test tests/test_batch_download.cjs tests/test_session_sync.cjs tests/test_chrome_connector.cjs
Set-Location frontend
npm ci
npm run build
Set-Location ..
```

发布维护者可在 Git 工作副本运行 `python deploy/build_release.py v1.0.0`。构建程序只从 HEAD 按文件清单打包，生成 ZIP、锁定该 ZIP 哈希的启动脚本和校验文件。维护自己的分支时，请先更新模板中的仓库地址。

## 许可

项目沿用 [MIT 许可证](LICENSE)。第三方库、模型与运行时按各自的许可证分发。网页依赖的许可说明见 [THIRD-PARTY-NOTICES.txt](frontend/dist/THIRD-PARTY-NOTICES.txt)。仓库不含模型权重、用户媒体、任务历史或登录会话。
