# 课程报告

- [中文 Markdown 报告](report.md)可直接阅读，含主表、两张成本图、消融、失败案例和复核说明。
- [LaTeX 源稿](main.tex)及[参考文献](../文献调研/references.bib)保留在仓库内。
- [项目贡献核对表](contributions.md) 供成员确认实名和实际完成事项。提交前请把确认后的分工填入报告附录。
- [扩展结果归档](../../data/extension-results/README.md) 和 [Qasper 结果归档](../../data/qasper/results/README.md)包含逐题输入、输出与运行设置。

## 编译

在拥有 Microsoft YaHei 字体和 CTeX 的环境中，进入本目录，以 XeLaTeX 编译。换到其它平台时将字体配置替换为本机相应字体。

~~~powershell
xelatex main.tex
bibtex main
xelatex main.tex
xelatex main.tex
~~~
