export MODEL_PROVIDER=openai
export OPENAI_MODEL=gpt-4.1-mini
export OPENAI_BASE_URL=https://api.openai.com/v1

export LOCAL_MODEL=meta-llama/Llama-3.2-3B-Instruct
export SGLANG_HOST=127.0.0.1
export SGLANG_BIND_HOST=127.0.0.1
export SGLANG_PORT=30000
export SGLANG_TOOL_PARSER=llama3

export MAX_ACTIVE_RUNS=3
export MAX_PARALLEL_TASKS=3
export MAX_REVISIONS=1
export RUN_TIMEOUT_SECONDS=600
export MODEL_TIMEOUT_SECONDS=60

export MCP_GITHUB_REPO=genji970/multi-agent-service
export MCP_FILESYSTEM_ROOT=mcp_files
export MCP_POSTGRES_ENABLED=true
export MCP_POSTGRES_TABLES=""

export HF_CHECKPOINT_REPO=changgyu/serving_llm
export CHECKPOINT_DIR=data/ours
export TRAIN_SAVE_STEPS=4
export TRAIN_MAX_LENGTH=512
export TRAIN_LEARNING_RATE=0.00001
export SERVE_CHECKPOINT=false

export GRPO_SEED=42
export GRPO_ROUNDS=3
export GRPO_GROUPS_PER_ROUND=8
export GRPO_GROUP_SIZE=4
export GRPO_MAX_NEW_TOKENS=12
export GRPO_EPOCHS=2
export GRPO_CLIP=0.2
export GRPO_KL_BETA=0.04
export GRPO_EVAL_SIZE=8
