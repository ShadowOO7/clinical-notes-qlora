from mlx_lm.lora import main
import mlx.core as mx

main()
print('Peak MLX GiB', mx.get_peak_memory()/2**30)
