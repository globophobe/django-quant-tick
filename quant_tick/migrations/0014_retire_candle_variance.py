from django.db import migrations


class Migration(migrations.Migration):
    dependencies = [
        ("quant_tick", "0013_trade_paths_and_candle_indexes"),
    ]

    # Older workers still select the nullable column during a rolling upgrade.
    operations = [
        migrations.SeparateDatabaseAndState(
            state_operations=[
                migrations.RemoveField(
                    model_name="candledata",
                    name="realized_variance",
                ),
            ],
        ),
    ]
