import django.db.models.fields.json
import quant_tick.models.trades
from django.db import migrations, models


class Migration(migrations.Migration):
    dependencies = [
        ("quant_tick", "0011_checkpoint_files"),
    ]

    operations = [
        migrations.AlterField(
            model_name="checkpoint",
            name="checkpoint_type",
            field=models.CharField(
                choices=[
                    ("phoenix_positions", "Phoenix positions"),
                    ("phoenix_snapshot", "Phoenix snapshot"),
                    ("liquidation_exposure", "Liquidation exposure"),
                    ("phoenix_risk_parameters", "Phoenix risk parameters"),
                ],
                max_length=255,
            ),
        ),
        migrations.AlterField(
            model_name="tradedata",
            name="aggregated_data",
            field=models.FileField(
                blank=True,
                max_length=1024,
                upload_to=quant_tick.models.trades.upload_aggregated_data_to,
                verbose_name="aggregated data",
            ),
        ),
        migrations.AlterField(
            model_name="tradedata",
            name="filtered_data",
            field=models.FileField(
                blank=True,
                max_length=1024,
                upload_to=quant_tick.models.trades.upload_filtered_data_to,
                verbose_name="filtered data",
            ),
        ),
        migrations.AlterField(
            model_name="tradedata",
            name="raw_data",
            field=models.FileField(
                blank=True,
                max_length=1024,
                upload_to=quant_tick.models.trades.upload_raw_data_to,
                verbose_name="raw data",
            ),
        ),
        migrations.AddIndex(
            model_name="candlecache",
            index=models.Index(
                fields=["candle", "timestamp"], name="candle_cache_series_time"
            ),
        ),
        migrations.AddIndex(
            model_name="exchangecandledata",
            index=models.Index(
                models.F("symbol"),
                models.F("frequency"),
                django.db.models.fields.json.KeyTextTransform(
                    "_native_close", "json_data"
                ),
                condition=models.Q(("json_data__has_key", "_native_close")),
                name="exchange_candle_native_close",
            ),
        ),
        migrations.AlterField(
            model_name="candledata",
            name="realized_variance",
            field=models.DecimalField(
                decimal_places=38,
                editable=False,
                max_digits=76,
                null=True,
                verbose_name="realized variance",
            ),
        ),
    ]
