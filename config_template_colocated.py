# -*- coding: utf-8 -*-
"""混部（Hybrid）形态 config 模板 —— cp config_template_colocated.py config.py 后按环境修改"""

# 数据集存放路径（绝对路径，需提前 mkdir）
DATASET_PATH = "/path/to/dataset_dir"

# ais_bench 工作路径，`pip show ais-bench-benchmark` 查询 Location
WORK_PATH = "/usr/local/python3.11/lib/python3.11/site-packages"

# 服务化模型名（与 vllm serve --served-model-name 一致）
MODEL_NAME = "your-model-name"

# 模型权重路径（读取 tokenizer 用）
MODEL_PATH = "/path/to/model_weights"

# 请求目的地址：混部形态直填 vLLM 服务地址（单实例多 DP 时填对外暴露的统一端口）
HOST_IP = "192.168.1.10"
HOST_PORT = "8000"

# 鉴权信息（如服务未开启鉴权则留空）
API_KEY = ""

# 性能统计口径：stable_stage（稳态窗口，默认）/ default_perf（全量请求）
# warmup 阶段始终固定 default_perf（数据量太小无法形成稳态窗口），此处只控制全量阶段
DEFAULT_PERFORMANCE_TEST = "stable_stage"

# 均匀到达：True 且 --request_rate>0 时，按固定间隔 1/RPS 发送请求（burstiness=0），
# 避免默认的突发/成簇到达；request_rate=0 时自动关闭；命令行 --uniform_traffic 可临时开启，二者取或
UNIFORM_TRAFFIC = False

# aisbench 输出保存路径（可被 --output_dir 覆盖）
OUTPUT_DIR = "./outputs/default"

# --prefix_test 各 DP 域命中率查询地址：
#   格式 ["{ip}:{port}", ...]，留空 [] 则默认 HOST_IP:HOST_PORT
#   按部署形态填写（详见 README「DP 部署形态与 metrics 配置」）：
#     单实例内部 DP（--data-parallel-size N --api-server-count 1）填服务地址本身即可；
#     多 API server（--api-server-count N）或多实例部署时列出全部端口
POD_INFO = []   # 例: ["192.168.1.10:8000"]

# ===== 运行时指标监控（可选）=====
# 填 vLLM 引擎自身的 metrics 端口（不要填 proxy），测试期间每秒采集并生成 HTML 报告
# 留空 "" 则不启用监控
#
# 按 DP 部署形态填写（三种形态详见 README「DP 部署形态与 metrics 配置」）：
#   单实例内部 DP（--data-parallel-size N --api-server-count 1）：
#     一个端口返回全部 DP 域数据（engine 标签区分），填 1 个地址即可
#   多 API server（--api-server-count N）或多实例部署：
#     每端口仅本 DP 域，逗号分隔列出全部端口
M_LISTEN_SERVER = ""   # 例: "192.168.1.10:8000"（vLLM 引擎端口，多端口逗号分隔）

# 混部形态下以下两项留空（M_LISTEN_SERVER 优先级最高，填了 P/D 也不会生效）
P_LISTEN_SERVER = ""
D_LISTEN_SERVER = ""
