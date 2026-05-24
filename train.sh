cd /miaoqing/zzt/original_countGD_training_code/new
export TMPDIR=/home/qmiao/
export CUDA_VISIBLE_DEVICES=GPU-37462f8b-3e7c-6705-e243-1aec1c06a6b2

nohup python -u main.py --output_dir ./gdino_train -c config/cfg_fsc147_vit_b.py --datasets config/datasets_fsc147.json --pretrain_model_path checkpoints/groundingdino_swinb_cogcoor.pth --options text_encoder_type=checkpoints/bert-base-uncased --amp --debug_exemplars --debug_exemplars_steps 20 >>./training.log 2>&1 & 
