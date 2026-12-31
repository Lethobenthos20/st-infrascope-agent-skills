# 采集与报告产物

1. 登记采集须提供模型、硬件、阶段、工作负载与 rank。记录实际并行拓扑，保留原窗口、时间戳、设备和物理 ID。折算工作簿带入源表折算时间。跨 rank 仅使用有证据支持的 PP 偏移。
2. 编译输入包含 run、data、ontology、每阶段规则与指纹、annotations、groups，以及已归档的 evidence。成员可用 GET /api/runs/<id>/report?view=compiler-input 读取当前版本。新采集也可直接在本地读取源文件与随包注册表。
3. 编译产出 report.html 与 capture.json。每次发布的 POST /api/agent-reports/<id> 提交这两份文件。服务端根据已授权 run 的输入逐字节复算，重新编译后可再次提交。查看和下载均遵循该 run 的读取权限。
4. 模型职责和层归属来自注册表、物理层证据及当前 IR。若缺少已注册模型节点，保留原始证据。阶段 ID、rank 和时间戳只用于恢复对应的物理来源。
