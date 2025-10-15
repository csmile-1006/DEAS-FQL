AGENT_NAME=deas
DEVICE_ID=${1}
SEED=${2}
ACTION_SEQUENCE=${3}
TASK_NAME=${4}
TASK_ID=${5}
OFFLINE_STEPS=1000000
BATCH_SIZE=256
TASK="${TASK_NAME}-play-singletask-task${TASK_ID}-v0"
ALPHA=${6}
DISCOUNT1=${7:-0.999}
DISCOUNT2=${8:-0.999}
ACTOR_TYPE="medium"
if [[ "${TASK_NAME}" == *cube* ]]; then
    VALUE_TYPE1="bro"
else
    VALUE_TYPE1="mlp"
fi
VALUE_TYPE2="tiny"
CRITIC_TYPE="medium"
SUPPORT_TYPE=${9:-"universal"}
NORMALIZE_Q_LOSS=${10:-"False"}

CMD="CUDA_VISIBLE_DEVICES=${DEVICE_ID}"
CMD="${CMD} MUJOCO_GL=egl"
CMD="${CMD} MUJOCO_EGL_DEVICE_ID=${DEVICE_ID}"
CMD="${CMD} python main.py"
CMD="${CMD} --seed=${SEED}"
CMD="${CMD} --env_name=${TASK}"
CMD="${CMD} --action_sequence=${ACTION_SEQUENCE}"
CMD="${CMD} --nstep=1"
CMD="${CMD} --save_dir=./exp/"
CMD="${CMD} --offline_steps=${OFFLINE_STEPS}"
CMD="${CMD} --project_name=DEAS"
CMD="${CMD} --agent=agents/${AGENT_NAME}.py"
CMD="${CMD} --agent.batch_size=${BATCH_SIZE}"
CMD="${CMD} --agent.nstep=1"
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
CMD="${CMD} --run_group=${AGENT_NAME}_as${ACTION_SEQUENCE}_alp${ALPHA}_dis${DISCOUNT1}_dis2${DISCOUNT2}"
CMD="${CMD} --agent.value_type1=${VALUE_TYPE1}"
CMD="${CMD} --agent.value_type2=${VALUE_TYPE2}"
CMD="${CMD} --agent.critic_type=${CRITIC_TYPE}"
CMD="${CMD} --agent.actor_type=${ACTOR_TYPE}"
CMD="${CMD} --support_type=${SUPPORT_TYPE}"
echo "${CMD}"
eval "${CMD}"
