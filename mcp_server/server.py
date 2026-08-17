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

# FastMCP — обёртка из официального Python MCP SDK: по функции, помеченной
# @mcp.tool(), она сама строит MCP tool definition (имя, JSON Schema
# аргументов из type hints, описание из docstring) и раздаёт список таких
# инструментов клиентам по протоколу — вручную ничего сериализовать не нужно.
from mcp.server.fastmcp import FastMCP

# Обёртка над CATALOG (см. catalog.py) — сам FastMCP ничего не знает о
# структуре данных, только вызывает эти функции и сериализует их return.
from catalog import list_categories, list_services, list_subservices

# "it-support-catalog" — имя сервера, попадает в метаданные MCP-хендшейка
# (клиент видит его при подключении, на маршрутизацию не влияет).
# host="0.0.0.0" — слушать на всех интерфейсах контейнера, иначе backend
# (другой контейнер) не достучится по имени сервиса mcp-server из
# docker-compose; port=8001 совпадает с EXPOSE в Dockerfile и портом,
# который backend использует в MCP_SERVER_URL.
mcp = FastMCP("it-support-catalog", host="0.0.0.0", port=8001)


# ВАЖНО: docstring каждой функции ниже — это не просто документация для
# человека, а описание инструмента, которое реально видит LLM-агент и по
# которому решает, когда и с какими аргументами его вызывать. Меняя
# докстринг, вы меняете поведение агента.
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
    # transport="streamable-http" — HTTP-эндпоинт (POST /mcp), а не stdio:
    # именно поэтому backend подключается к mcp-server по сети
    # (MultiServerMCPClient с transport="streamable_http" в agent.py), а
    # не запускает его как подпроцесс.
    mcp.run(transport="streamable-http")
