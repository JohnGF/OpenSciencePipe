"""
Modular LaTeX Table Exporters Package
Provides single-responsibility table exporters for IEEEtran paper scaffolds.
"""
from .author_exporter import export_author_table
from .keywords_exporter import export_keywords_table
from .cocitation_exporter import export_cocitation_tables
from .coupling_exporter import export_coupling_tables
from .llm_exporter import export_llm_table
from .temporal_exporter import export_temporal_table
from .country_exporter import export_country_table
from .bertopic_exporter import export_bertopic_table
from .method_application_exporter import export_method_application_table
from .query_exporter import export_query_table
from .meta_exporter import export_meta_tables
from .egm_exporter import export_egm_tables
from .coword_exporter import export_coword_themes_table
from .author_cocitation_exporter import export_author_cocitation_table
from .thematic_evolution_exporter import export_thematic_evolution_table
from .historiograph_exporter import export_historiograph_table
from .rpys_exporter import export_rpys_table
from .scientometrics_exporter import export_bradford_table, export_author_impact_table
from .aggregated_coupling_exporter import export_aggregated_coupling_table
from .tool_comparison_exporter import export_tool_comparison_table

__all__ = [
    "export_author_table",
    "export_keywords_table",
    "export_cocitation_tables",
    "export_coupling_tables",
    "export_llm_table",
    "export_temporal_table",
    "export_country_table",
    "export_bertopic_table",
    "export_method_application_table",
    "export_query_table",
    "export_meta_tables",
    "export_egm_tables",
    "export_coword_themes_table",
    "export_author_cocitation_table",
    "export_thematic_evolution_table",
    "export_historiograph_table",
    "export_rpys_table",
    "export_bradford_table",
    "export_author_impact_table",
    "export_aggregated_coupling_table",
    "export_tool_comparison_table",
]

