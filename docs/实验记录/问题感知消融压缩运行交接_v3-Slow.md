# 问题感知消融压缩运行交接 v3-Slow

本记录接续《问题感知消融压缩运行_v2-Slow.md》，供本机关闭、对话断开后恢复检查。当前只授权执行压缩，后续问答与评分尚未启动。

## 已启动任务

服务器账号主目录下的ldcqa-query-pilot中，两个nohup进程分别在TITAN RTX 0和1处理81题、80题。每题生成A/B/C/D四组1024预算上下文，目标共161题、644份。最后检查完成52+36=88题，各批失败数为0。此数字为检查时快照，以服务器日志为准。

- ablation1024-part0.log、ablation1024-part1.log为逐题运行日志。
- ablation1024-part0/、ablation1024-part1/分别保存A.json、B.json、C.json、D.json和failures.json。结果每题写盘。
- finalize_ablation1024.py已由nohup启动，等待两批结束，检查题号完整性、预算、正文来源、配对段落顺序及四组共同目标。
- ablation1024-finalize.log记录收尾结果。最终状态保存在ablation1024-final/completion.json，只有全部644份通过时才标completed。
- 成功后生成ablation1024-final.tar.gz，包含四组完整上下文、元数据、校验摘要及两批日志。

## 恢复顺序

重新连接服务器，进入ldcqa-query-pilot。先查看ablation1024-final/completion.json和ablation1024-finalize.log。如果尚无最终状态，查看两批日志最后几行及进程。若标validation_failed，先诊断具体问题并保留失败耗时，重新生成校验结果时采用新目录。

成功后下载ablation1024-final.tar.gz，在本地新outputs目录解包，再核对四组各161题和摘要。与既有A正文逐题比较，以决定后续哪些A回答能复用。该交接不含服务器密码或API密钥。

本机关闭只影响当前对话和后续下载，服务器压缩和收尾任务已在后台运行。断开期间的完成状态由日志记录，重新连接后读取。
