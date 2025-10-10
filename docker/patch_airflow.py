#!/usr/bin/env python3
"""Patch Airflow 3.0.2 Pydantic validation bug in dag_run.py"""

from pathlib import Path

dag_run_file = Path("/home/airflow/.local/lib/python3.12/site-packages/airflow/api_fastapi/core_api/datamodels/dag_run.py")

if dag_run_file.exists():
    content = dag_run_file.read_text()
    
    # The bug is that check_data_intervals receives 'self' (the model instance)
    # but the code tries to access it as 'values' dict
    # We need to change: if (values.data_interval_start is None)
    # To: if (self.data_interval_start is None)
    
    old_code = '''    @model_validator(mode="after")
    def check_data_intervals(cls, values):
        if (values.data_interval_start is None) != (values.data_interval_end is None):
            raise ValueError(
                "Either both data_interval_start and data_interval_end must be provided or both must be None"
            )
        return values'''
    
    new_code = '''    @model_validator(mode="after")
    def check_data_intervals(self):
        if (self.data_interval_start is None) != (self.data_interval_end is None):
            raise ValueError(
                "Either both data_interval_start and data_interval_end must be provided or both must be None"
            )
        return self'''
    
    if old_code in content:
        content = content.replace(old_code, new_code)
        dag_run_file.write_text(content)
        print("✅ Patched dag_run.py successfully")
    else:
        print("⚠️  Pattern not found - maybe already patched or different version")
else:
    print("❌ dag_run.py not found")
