"""Fixed public prompts for each kind of use. Nothing here comes from the user's sessions."""

import math

from .models import require

# Share of the context filled by the input, its cap in tokens and the tokens generated.
WORKLOADS = {
    "chat": (0.0, 0, 48),
    "codigo": (0.35, 3000, 48),
    "documentos": (0.65, 6000, 24),
}
PROFILES = {"auto": tuple(WORKLOADS), **{name: (name,) for name in WORKLOADS}}
MARGIN = 96

QUESTIONS = (
    "¿Por qué el cielo se ve azul durante el día y rojizo al atardecer? Explícalo con sencillez.",
    "Tengo invitados el sábado y uno es celíaco. Propón un menú fácil y explica cómo organizarme.",
    "Resume las diferencias entre alquilar y comprar una vivienda para alguien de treinta años.",
    "Escribe un correo amable para aplazar una reunión y proponer dos fechas alternativas.",
    "¿Qué ejercicios puedo hacer en casa si paso ocho horas sentado? Dame una rutina breve.",
    "Explica qué es la inflación con un ejemplo de la compra semanal y di cómo me afecta.",
    "Mi planta tiene las hojas amarillas y la tierra húmeda. ¿Qué le ocurre y qué debo hacer?",
    "Recomienda un plan de tres días en Lisboa para una pareja a la que le gusta caminar.",
    "¿Cómo le explicarías a un niño de ocho años por qué hay estaciones en el año?",
    "Compara el tren y el avión para un viaje de seiscientos kilómetros, con ventajas y pegas.",
)

FUNCTIONS = (
    '''def load_orders_{n}(path, limit={k}):
    """Read orders and skip rows without a customer."""
    orders = []
    with open(path, encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if not row["customer"]:
                continue
            orders.append(Order(int(row["id"]), row["customer"], Decimal(row["total"])))
            if len(orders) == limit:
                break
    return orders
''',
    '''class RateLimiter{n}:
    def __init__(self, capacity={k}, refill=0.5):
        self.capacity, self.refill = capacity, refill
        self.tokens, self.updated = capacity, time.monotonic()

    def allow(self, cost=1):
        now = time.monotonic()
        self.tokens = min(self.capacity, self.tokens + (now - self.updated) * self.refill)
        self.updated = now
        if self.tokens < cost:
            return False
        self.tokens -= cost
        return True
''',
    '''async def fetch_page_{n}(session, url, retries={k}):
    for attempt in range(retries):
        try:
            async with session.get(url, timeout=10) as response:
                response.raise_for_status()
                return await response.json()
        except (ClientError, TimeoutError) as error:
            logger.warning("attempt %d failed: %s", attempt, error)
            await asyncio.sleep(2**attempt)
    raise RuntimeError(f"no answer from {{url}}")
''',
    '''def shortest_path_{n}(graph, source, target, limit={k}):
    queue, best = [(0, source, ())], {{}}
    while queue:
        cost, node, path = heapq.heappop(queue)
        if node == target:
            return cost, (*path, node)
        if len(path) > limit or best.get(node, math.inf) <= cost:
            continue
        best[node] = cost
        for neighbour, weight in graph[node].items():
            heapq.heappush(queue, (cost + weight, neighbour, (*path, node)))
    return None
''',
)
TASKS = (
    "Revisa este módulo, señala un error posible y escribe la función corregida.",
    "Añade una función que agrupe los pedidos por cliente y sume sus importes. Incluye pruebas.",
    "Refactoriza el módulo para separar la lectura de datos de la lógica y muestra el código.",
)

PARAGRAPHS = (
    "En el ejercicio {y}, la cooperativa atendió a {k} socios y amplió el almacén de la comarca. "
    "La inversión se financió con reservas propias y un préstamo a doce años.",
    "El informe técnico número {n} describe la reparación del puente sobre el río. Los ingenieros "
    "midieron vibraciones durante {k} días y sustituyeron los apoyos del lado norte.",
    "La biblioteca municipal prestó {k} libros en {y}. Las novelas fueron lo más solicitado, "
    "seguidas de las guías de viaje y de los manuales de cocina.",
    "Según el acta {n}, el consejo aprobó por mayoría el nuevo horario de atención. Dos vocales "
    "pidieron que constara su desacuerdo con el cierre de los viernes por la tarde.",
    "El ensayo clínico incluyó a {k} voluntarios de cuatro hospitales. Ningún participante "
    "abandonó por efectos adversos, aunque el seguimiento se redujo a seis meses.",
    "La cosecha de aceituna de {y} se adelantó por la sequía. El rendimiento bajó, pero la "
    "calidad del aceite permitió mantener los precios acordados con los distribuidores.",
    "El contrato {n} obliga al proveedor a responder en menos de {k} horas. En caso de retraso "
    "se aplica una penalización proporcional al importe mensual del servicio.",
    "Durante la excavación aparecieron {k} fragmentos de cerámica y una moneda. El equipo cree "
    "que el edificio se utilizó como taller antes de convertirse en vivienda.",
)
REQUESTS = (
    "Resume el documento en cinco puntos y cita los datos más importantes.",
    "¿Qué decisiones y plazos aparecen en el documento? Enuméralos por orden.",
    "Indica qué partes del documento hablan de dinero y qué conclusiones se obtienen.",
)


def body(name, index, characters):
    """Deterministic text of the requested length. Each round starts at a different item."""
    if name == "chat":
        return ""
    items = FUNCTIONS if name == "codigo" else PARAGRAPHS
    pieces, size, i = [], 0, index * 3 + 1
    while size < characters:
        text = items[i % len(items)].format(n=100 + i, k=3 + i * 7 % 400, y=1990 + i * 3 % 34)
        pieces.append(text)
        size += len(text) + 2
        i += 1
    return "\n\n".join(pieces)[:characters]


def compose(name, index, text):
    if name == "chat":
        return QUESTIONS[index % len(QUESTIONS)]
    if name == "codigo":
        return f"```python\n{text}\n```\n\n{TASKS[index % len(TASKS)]}"
    return f"Documento:\n\n{text}\n\n{REQUESTS[index % len(REQUESTS)]}"


def budget(name, context, tokens=None):
    """Input and output tokens that this workload uses with the given context."""
    share, cap, output = WORKLOADS[name]
    output = min(tokens or output, context // 4)
    return min(int(context * share), cap, context - output - MARGIN), output


def message(name, index, context, count, tokens=None):
    """Fit the text to its token budget with the model's own tokenizer."""
    target, output = budget(name, context, tokens)
    room = context - output - MARGIN
    length = max(0, target) * 4
    for _ in range(6):
        text = compose(name, index, body(name, index, length))
        used = count(text)
        if used <= (room if name == "chat" else target):
            return text, output
        length = math.floor(length * max(0, target) / used * 0.98)
    require(used <= room, "El contexto es demasiado pequeño para medir este uso")
    return text, output
