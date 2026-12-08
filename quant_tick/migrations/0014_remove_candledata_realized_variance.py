from django.db import migrations


class Migration(migrations.Migration):
    dependencies = [
        ("quant_tick", "0013_trade_paths_and_candle_indexes"),
    ]

    operations = [
        migrations.RemoveField(
            model_name="candledata",
            name="realized_variance",
        ),
    ]
