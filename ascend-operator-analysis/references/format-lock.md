# 报告格式与重放

交付版式、内联读图脚本、标注桥和签名清单由同一工作台编译器生成。将原始输入、正式 HTML 和 capture.json 保存在同一输出目录，再运行：

    python scripts/check_report_format.py --report result/report.html

如果输入或清单保存在别处，使用 --input 和 --manifest 指定。检查会从输入完整重编，核对 HTML 字节以及 capture.json 的所有字段。
