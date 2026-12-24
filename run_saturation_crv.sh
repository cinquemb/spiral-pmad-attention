for L_VAL in 1024 2048 4096 8192 16384 32768; do
    echo "=== Lookback L = $L_VAL ==="
    ./spiral_pmad_bench_19_pmad_only wikitext103_bpe_full.txt --load pmad_wiki $L_VAL
done
