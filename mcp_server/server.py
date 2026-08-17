"""
MCP-сервер (Model Context Protocol — стандартный протокол, по которому
LLM-агент подключается к внешним инструментам/данным вне зависимости
от того, кто их написал).

Здесь мы публикуем три инструмента, через которые ReAct-агент
исследует справочник категорий обращений техподдержки:
    - get_categories()
    - get_services(category)
    - get_subservices(category, service)

Запускается через HTTP-транспорт (streamable-http), поэтому
агент может подключаться к нему по сети из другого контейнера.
"""

from mcp.server.fastmcp import FastMCP

from catalog import list_categories, list_services, list_subservices

mcp = FastMCP("it-support-catalog", host="0.0.0.0", port=8001)


@mcp.tool()
def get_categories() -> list[dict]:
    """Вернуть список всех категорий обращений в техподдержку с описанием.

    Используй этот инструмент первым, чтобы понять, к какой категории
    может относиться обращение пользователя.
    """
    return list_categories()


@mcp.tool()
def get_services(category: str) -> list[str]:
    """Вернуть список сервисов (систем), относящихся к указанной категории.

    Args:
        category: точное название категории, например "Инцидентный запрос".
    """
    return list_services(category)


@mcp.tool()
def get_subservices(category: str, service: str) -> list[str]:
    """Вернуть список подсервисов для указанного сервиса внутри категории.

    Если для сервиса подсервисов нет — вернётся пустой список,
    это нормально (не все сервисы детализируются дальше).

    Args:
        category: название категории.
        service: название сервиса из этой категории.
    """
    return list_subservices(category, service)


if __name__ == "__main__":
    mcp.run(transport="streamable-http")
