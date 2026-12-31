# 分阶段执行参考

## 输入

需要先收集：宿主机、镜像、容器名、共享盘、代理、CANN 根目录、SOC_VERSION、vLLM-Ascend selector、vLLM selector、PR/patch。版本不使用历史默认值。

main 且未指定 vLLM selector 时读取 `.github/vllm-main-verified.commit`；PR 则通过 `refs/remotes/origin/pr-N` 获取。记录实际 HEAD 和工作树 diff。

## 脚本边界

脚本只固定稳定动作，不负责替用户选择版本或一键完成整套安装：

```bash
source scripts/configure_proxy_env.sh
bash scripts/sync_vllm_sources.sh
# 人工应用 PR/patch、加载 CANN、选择 SOC_VERSION 后编译
bash scripts/verify_vllm_environment.sh
```

## 编译命令

```bash
cd "$VLLM_DIR"
VLLM_TARGET_DEVICE=empty python -m pip install -v -e . --no-deps --no-build-isolation
cd "$VLLM_ASCEND_DIR"
COMPILE_CUSTOM_KERNELS=1 python -m pip install -v -e . --no-deps --no-build-isolation
```

## 验收

确认两个 package 的 import 路径、版本、HEAD、PR/patch 和 CANN/SOC 配置；`pip check` 只做诊断，单独报告镜像预装包冲突。

## 故障

Docker 空间问题分开检查块空间和 inode；Git 代理问题检查大小写代理变量和旧 Git 配置；依赖解析错误回到 verified commit；CANN 算子错误保存第一处真实错误并检查完整兼容矩阵。
