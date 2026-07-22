
# backbone's hyperparameters
# --reg_weight  --hidden_dropout_prob --M

python main.py --model_type UniCon_TV --data_name LastFM --reg_weight 1e-3 --hidden_dropout_prob 0.4 --lr 1e-3 --geo_alpha 0.15 --geo_beta 1e-6 --range 0.1 --pid_eta 0.01

python main.py --model_type UniCon_TV --data_name Yelp --lr 1e-4 --reg_weight 1e-3  --hidden_dropout_prob 0.3  --M 16 --geo_alpha 1e-4 --geo_beta 1e-4 --range 0.1 --pid_eta 0.01

python main.py --model_type UniCon_TV --data_name ML-1M --reg_weight 1e-05  --hidden_dropout_prob 0.3 --M 8 --geo_alpha 3.5e-5 --geo_beta 3.5e-5 --range 0.1 --pid_eta 0.01

python main.py --model_type UniCon_TV --data_name DoubanM --reg_weight 1e-05  --hidden_dropout_prob 0.3 --M 8  --geo_alpha 1e-2 --geo_beta 1e-2 --range 0.01 --pid_eta 0.001
