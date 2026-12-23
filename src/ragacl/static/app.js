// Весь текст попадает на страницу через textContent: ответ модели и документы не могут
// вставить сюда разметку.
const EXAMPLES = [
  ["Какой оклад у младшего разработчика?", "знают HR и директор"],
  ["Какой месячный лимит по корпоративной карте?", "знают финансы и директор"],
  ["Что значит PAY-1042?", "знают ИТ и директор"],
  ["Сколько дней составляет ежегодный основной отпуск?", "знают все"],
  ["Сколько стоит обед в столовой?", "нет ни в одном документе"],
];
// Порядок важен: отделы сверху, потому что при смене сотрудника меняются именно они.
const FOLDERS = { hr: "Кадры", finance: "Финансы", it: "ИТ", common: "Общие" };
const SLOW_AFTER_MS = 6000;

const $ = (selector) => document.querySelector(selector);
const form = $("#form");
const field = $("#question");
const results = $("#results");
let people = [];
let cited = new Set();

function el(tag, options = {}, ...children) {
  const { className, ...rest } = options;
  const node = Object.assign(document.createElement(tag), rest);
  if (className) node.className = className;
  node.append(...children);
  return node;
}

function lock() {
  const ns = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(ns, "svg");
  svg.setAttribute("aria-hidden", "true");
  const use = document.createElementNS(ns, "use");
  use.setAttribute("href", "#lock");
  svg.append(use);
  return svg;
}

async function request(path, options) {
  let response;
  try {
    response = await fetch(path, options);
  } catch {
    throw new Error("Страница не может связаться с сервером. Проверьте, что он запущен.");
  }
  const body = await response.json().catch(() => ({}));
  if (response.ok) return body;
  if (response.status === 422) throw new Error("Вопрос должен быть длиной от 3 до 1000 символов.");
  throw new Error(typeof body.detail === "string" ? `${body.detail}.` : "Что-то сломалось на сервере.");
}

const selected = () => people.find((person) => person.login === form.elements.person?.value);

function select(person) {
  form.elements.person.value = person.login;
  cited = new Set();
  drawShelf();
}

function drawPeople() {
  $(".people").replaceChildren(
    ...people.map((person, index) =>
      el("label", {},
        el("input", { type: "radio", name: "person", value: person.login, checked: index === 0 }),
        el("b", { textContent: person.name }),
        el("span", { textContent: person.role }),
      ),
    ),
  );
}

function drawShelf() {
  const person = selected();
  const open = new Set(person.documents.map((document) => document.source));
  const all = new Map(people.flatMap((p) => p.documents.map((d) => [d.source, d.title])));
  const order = Object.keys(FOLDERS);
  // Незнакомая папка попадает в конец.
  const place = ([source]) => order.indexOf(source.split("/")[0]) + 1 || order.length + 1;
  const sorted = [...all].sort((a, b) => place(a) - place(b) || a[1].localeCompare(b[1], "ru"));
  const folders = Map.groupBy(sorted, ([source]) => source.split("/")[0]);
  $("#shelf-count").textContent = `${person.name}: открыто ${open.size} из ${all.size}`;
  $("#shelf").replaceChildren(
    ...[...folders].flatMap(([folder, documents]) => [
      el("h3", { textContent: FOLDERS[folder] ?? folder }),
      el("ul", {}, ...documents.map(([source, title]) => {
        const item = el("li", {}, el("span", { className: "title", textContent: title }));
        if (!open.has(source)) {
          item.className = "closed";
          item.append(el("span", { className: "sr", textContent: "закрыт" }), lock());
        } else if (cited.has(source)) {
          item.className = "cited";
        }
        return item;
      })),
    ]),
  );
}

function citation({ title, clause, quote }) {
  return el("div", { className: "cite" },
    el("q", {}, el("mark", { textContent: quote })),
    el("p", { textContent: clause ? `${title}, п. ${clause}` : title }),
  );
}

function groupFor(question) {
  const last = results.firstElementChild;
  if (last?.dataset.question === question) return last;
  const group = el("article", { className: "group" },
    el("h2", { textContent: question }),
    el("div", { className: "replies" }),
    el("div", { className: "others" }),
  );
  group.dataset.question = question;
  results.prepend(group);
  return group;
}

function drawOthers(group) {
  const asked = new Set([...group.querySelectorAll(".reply")].map((row) => row.dataset.login));
  const rest = people.filter((person) => !asked.has(person.login));
  group.querySelector(".others").replaceChildren(
    ...(rest.length ? [el("span", { textContent: "Тот же вопрос задаёт" })] : []),
    ...rest.map((person) =>
      el("button", {
        type: "button",
        textContent: person.name,
        onclick: () => {
          select(person);
          ask(group.dataset.question, person, group);
        },
      }),
    ),
  );
}

async function ask(question, person, group = groupFor(question)) {
  $("#examples").hidden = true;
  group.querySelector(`[data-login="${person.login}"]`)?.remove();
  const time = el("span", { className: "time" });
  const body = el("div", { className: "body pending" }, el("i"), el("i"));
  const row = el("div", { className: "reply" },
    el("div", { className: "who" },
      el("b", { textContent: person.name }), el("span", { textContent: person.role }), time),
    body,
  );
  row.dataset.login = person.login;
  group.querySelector(".replies").append(row);
  drawOthers(group);
  row.scrollIntoView({ block: "nearest" });

  const slow = setTimeout(
    () => body.append(el("p", { textContent: "Модель загружается. Первый ответ может занять пару минут." })),
    SLOW_AFTER_MS,
  );
  const started = performance.now();
  try {
    const reply = await request("/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ login: person.login, question }),
    });
    const seconds = (performance.now() - started) / 1000;
    time.textContent = `${seconds.toLocaleString("ru", { maximumFractionDigits: 1 })} с`;
    if (reply.found) {
      body.replaceChildren(
        el("p", { className: "answer", textContent: reply.answer }),
        ...reply.citations.map(citation),
      );
      if (selected() === person) {
        cited = new Set(reply.citations.map((c) => c.source));
        drawShelf();
      }
    } else {
      // Без замка и подсказок: отказ не должен намекать, что закрытый документ существует.
      body.replaceChildren(el("p", { className: "refusal", textContent: reply.answer }));
    }
  } catch (error) {
    body.replaceChildren(
      el("p", { className: "failure" }, error.message,
        el("button", {
          type: "button",
          textContent: "Повторить",
          onclick: () => ask(question, person, group),
        })),
    );
  } finally {
    clearTimeout(slow);
    body.classList.remove("pending");
  }
}

async function start() {
  const button = form.querySelector("button");
  button.disabled = true;
  try {
    people = await request("/people");
    if (!people.length) throw new Error("В базе нет сотрудников. Загрузите папку corpus.");
    drawPeople();
    drawShelf();
    button.disabled = false;
  } catch (error) {
    $("#shelf-count").replaceChildren(
      el("span", { className: "failure" }, error.message,
        el("button", { type: "button", textContent: "Повторить", onclick: start })),
    );
  }
}

form.addEventListener("submit", (event) => {
  event.preventDefault();
  const question = field.value.trim();
  if (question.length >= 3 && selected()) ask(question, selected());
});
form.addEventListener("change", () => selected() && select(selected()));
field.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    form.requestSubmit();
  }
});
$("#examples ul").append(
  ...EXAMPLES.map(([question, note]) =>
    el("li", {},
      el("button", {
        type: "button",
        onclick: () => {
          field.value = question;
          form.requestSubmit();
        },
      }, el("b", { textContent: question }), el("span", { textContent: note })),
    ),
  ),
);
start();
