AGENT_NAME=nfql
DEVICE_ID=${1}
SEED=${2}
ACTION_SEQUENCE=1
TASK_NAME=${3}
TASK_ID=${4}
OFFLINE_STEPS=1000000
BATCH_SIZE=256
TASK="${TASK_NAME}-play-singletask-task${TASK_ID}-v0"
ALPHA=${5}
DISCOUNT1=${6:-0.99}
DISCOUNT2=${7:-0.99}
NSTEP=${8:-1}
NORMALIZE_Q_LOSS=${9:-"False"}


CMD="CUDA_VISIBLE_DEVICES=${DEVICE_ID}"
CMD="${CMD} MUJOCO_GL=egl"
CMD="${CMD} MUJOCO_EGL_DEVICE_ID=${DEVICE_ID}"
CMD="${CMD} python main.py"
CMD="${CMD} --seed=${SEED}"
CMD="${CMD} --env_name=${TASK}"
CMD="${CMD} --action_sequence=${ACTION_SEQUENCE}"
CMD="${CMD} --nstep=${NSTEP}"
CMD="${CMD} --save_dir=./exp/"
CMD="${CMD} --offline_steps=${OFFLINE_STEPS}"
CMD="${CMD} --project_name=DEAS"
CMD="${CMD} --agent=agents/${AGENT_NAME}.py"
CMD="${CMD} --agent.batch_size=${BATCH_SIZE}"
CMD="${CMD} --agent.nstep=${NSTEP}"
CMD="${CMD} --log_interval=10000"
CMD="${CMD} --eval_interval=100000"
CMD="${CMD} --save_interval=${OFFLINE_STEPS}"
CMD="${CMD} --eval_episodes=50"
CMD="${CMD} --discount=${DISCOUNT1}"
CMD="${CMD} --agent.discount=${DISCOUNT2}"
CMD="${CMD} --offline_steps=${OFFLINE_STEPS}"
CMD="${CMD} --save_interval=${OFFLINE_STEPS}"
CMD="${CMD} --agent.q_agg=min"
CMD="${CMD} --agent.alpha=${ALPHA}"
CMD="${CMD} --agent.normalize_q_loss=${NORMALIZE_Q_LOSS}"
CMD="${CMD} --agent.actor_layer_norm=False"
CMD="${CMD} --run_group=nfql_n${NSTEP}_alp${ALPHA}_dis${DISCOUNT1}_dis2${DISCOUNT2}"
CMD="${CMD} --agent.value_hidden_dims='(512, 512, 512, 512)'"
CMD="${CMD} --agent.actor_hidden_dims='(512, 512, 512, 512)'"
echo "${CMD}"
eval "${CMD}"
