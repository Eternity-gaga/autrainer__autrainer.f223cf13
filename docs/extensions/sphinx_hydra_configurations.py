import os
from typing import Any, Dict, List, Optional

from docutils import nodes
from sphinx.application import Sphinx
from sphinx.util.docutils import SphinxDirective
from sphinx.writers.html import HTML5Translator


class ConfigNode(nodes.General, nodes.Element): ...


def config_node_html(html: HTML5Translator, node: ConfigNode) -> None:
    cls = "literal-block-wrapper docutils container"
    html.body.append(html.starttag(node, "div", CLASS=cls))
    html.body.append(
        "<div class='code-block-caption'>"
        f"<span class='caption-text'>{node['caption']}</span>"
        f"<a class='headerlink' href='#{node['ids'][0]}' "
        "title='Link to this code'>#</a></div>"
    )


class ConfigurationsDirective(SphinxDirective):
    has_content = False
    option_spec = {
        "subdir": str,
        "configs": str,
        "headline": lambda _: True,
        "exact": lambda _: True,
    }

    @staticmethod
    def _select_config(f: str, config: str, exact: bool) -> bool:
        if exact:
            return f == f"{config}.yaml"
        return f.startswith(config) and f.endswith(".yaml")


def setup(app: Sphinx) -> Dict[str, Any]:
    app.add_node(
        ConfigNode,
        html=(
            config_node_html,
            lambda html, _: html.body.append("</div>"),
        ),
    )

    app.add_directive("configurations", ConfigurationsDirective)
    return {
        "version": "0.1.0",
        "parallel_read_safe": True,
        "parallel_write_safe": True,
    }
