for i in {2..500}
do
    workspace_name=novatrain
    aec2_name=novatrain-h100-cluster02
    job_name=qwen3-8b-collect-local-data-influence-${i}
    container_image_url=registry.cn-sh-01.sensecore.cn/novatrain_ccr/app-26aa6156d4374fdfb168438a8a064747-67b65b6d66-kcs9x:ryh-job-20250610074100
    training_framework=pytorch
    worker_nodes=1
    if [ "$aec2_name" = "novatrain-h100" ]; then
        worker_spec=N6lS.Iu.I80.2
    else
        worker_spec=N6lS.Iu.I10.2
    fi
    priority=HIGHEST
    storage_mount=13b4e41a-259d-11f0-9b32-02a5a80d9c01:/mnt/lustre
    command="cd /mnt/lustre/ryh_projects/Montessori-Instruct; source montessori/bin/activate; export HF_HOME=/mnt/lustre/data/huggingface; accelerate launch --config_file ./configs/fsdp2.yml ./src/collect_local_data_influence.py --config_file ./configs/collect_local_data_influence.yml --part_id ${i}"

    sco acp jobs create --workspace-name=${workspace_name} --aec2-name=${aec2_name} --job-name=${job_name} --priority=${priority} --container-image-url=${container_image_url} --training-framework=${training_framework} --worker-nodes=${worker_nodes}  --worker-spec=${worker_spec} --storage-mount=${storage_mount} --command="${command}"
done



