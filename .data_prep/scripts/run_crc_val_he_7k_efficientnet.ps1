foreach ($p in 0,0.1,0.2,0.5,1.0) {
    foreach ($s in 0,1,2) {
        .\.venv\Scripts\python run_experiment.py `
            --dataset CRC `
            --dataset_root crc_val_he_7k_binary `
            --model efficientnet_b0 `
            --mitigation baseline `
            --p_train $p `
            --seed $s `
            --seed_test $s `
            --epochs 12 `
            --border_width 2
    }
}
