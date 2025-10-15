AGENT_NAME=deas
DEVICE_ID=${1}
SEED=${2}
ACTION_SEQUENCE=${3}
TASK_NAME=${4}
TASK_ID=${5}
OFFLINE_STEPS=2500000
BATCH_SIZE=1024
TASK="${TASK_NAME}-play-singletask-task${TASK_ID}-v0"
ALPHA=${6}
DISCOUNT1=${7:-0.9}
DISCOUNT2=${8:-0.999}
ACTOR_TYPE="large"
if [[ "${TASK_NAME}" == *cube* ]]; then
    VALUE_TYPE1="bro"
else
    VALUE_TYPE1="mlp"
fi
VALUE_TYPE2="small"
CRITIC_TYPE="medium"
SUPPORT_TYPE=${9:-"universal"}
EXPECTILE=0.95
NUM_DATASETS=${10:-10}

CMD="CUDA_VISIBLE_DEVICES=${DEVICE_ID}"
CMD="${CMD} MUJOCO_GL=egl"
CMD="${CMD} MUJOCO_EGL_DEVICE_ID=${DEVICE_ID}"
CMD="${CMD} python main.py"
CMD="${CMD} --seed=${SEED}"
CMD="${CMD} --env_name=${TASK}"
CMD="${CMD} --action_sequence=${ACTION_SEQUENCE}"
CMD="${CMD} --nstep=1"
CMD="${CMD} --save_dir=./exp/${NUM_DATASETS}m"
CMD="${CMD} --offline_steps=${OFFLINE_STEPS}"
CMD="${CMD} --project_name=DEAS"
CMD="${CMD} --agent=agents/${AGENT_NAME}.py"
CMD="${CMD} --agent.batch_size=${BATCH_SIZE}"
CMD="${CMD} --agent.nstep=1"
CMD="${CMD} --log_interval=10000"
CMD="${CMD} --eval_interval=250000"
CMD="${CMD} --save_interval=${OFFLINE_STEPS}"
CMD="${CMD} --eval_episodes=50"
CMD="${CMD} --dataset_dir=~/.ogbench/data/${TASK_NAME}-play-100m-v0"
CMD="${CMD} --discount=${DISCOUNT1}"
CMD="${CMD} --agent.discount=${DISCOUNT2}"
CMD="${CMD} --offline_steps=${OFFLINE_STEPS}"
CMD="${CMD} --save_interval=${OFFLINE_STEPS}"
CMD="${CMD} --num_datasets=${NUM_DATASETS}"
CMD="${CMD} --agent.q_agg=min"
CMD="${CMD} --agent.alpha=${ALPHA}"
CMD="${CMD} --agent.normalize_q_loss=True"
CMD="${CMD} --agent.actor_layer_norm=True"
CMD="${CMD} --run_group=${AGENT_NAME}_as${ACTION_SEQUENCE}_alp${ALPHA}_dis${DISCOUNT1}_dis2${DISCOUNT2}_e${EXPECTILE}"
CMD="${CMD} --agent.value_type1=${VALUE_TYPE1}"
CMD="${CMD} --agent.value_type2=${VALUE_TYPE2}"
CMD="${CMD} --agent.critic_type=${CRITIC_TYPE}"
CMD="${CMD} --agent.actor_type=${ACTOR_TYPE}"
CMD="${CMD} --agent.expectile=${EXPECTILE}"
CMD="${CMD} --support_type=${SUPPORT_TYPE}"
echo "${CMD}"
eval "${CMD}"
