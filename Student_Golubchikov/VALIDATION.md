# Проверка реализации

- PyTorch: 2.6.0+cpu; Transformers: 4.57.6; CPU.
- `PYTHONPATH=src USE_TF=0 USE_FLAX=0 pytest -q tests/test_token_mlp.py`: **9 passed**.
- Проверено обучение маленького BERT со случайными весами без загрузки внешних моделей.
- Проверено точное совпадение весов BERT и MLP после непрерывного запуска и остановки/восстановления на CPU.
- Проверены синтаксис Python и всех исполняемых ячеек нового ноутбука.
- Исходные configs/baseline.json, configs/token_power.json и FreeLB_token_power.ipynb сохранены без изменений.
- После локальных тестов выполнены smoke-проверка и полное обучение BERT-base на SST-2 в Colab на Tesla T4. Все 6315 обновлений завершены; результаты сохранены в FreeLB_token_mlp.ipynb.

В тестовой среде было одно предупреждение от стороннего pytest-плагина anyio об устаревшем имени CallSpec2; проверки завершились успешно.
