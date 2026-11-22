// Teste funcional da interface do protótipo, num Chrome sem janela controlado pelo protocolo DevTools.
// Não precisa de nenhum pacote: usa o WebSocket e o fetch do Node 22 ou mais novo.
//
// Para cada caso do JSON de entrada, escolhe a foto, marca o sexo, toca em "Estimar peso" e lê o que
// aparece na tela (peso em kg, em arrobas, margem, avisos e erros). Os casos com "salvar" são guardados
// no histórico com lote e brinco. Depois abre o histórico do rebanho e o do animal, recarrega a página e
// confere se o histórico continua lá. Cada etapa gera uma captura de tela.
//
// Uso: node pipeline/teste_interface.mjs <casos.json> <pasta de saída> [url] [chrome]
//   casos.json: [{"nome": "...", "caminho": "/foto.jpg", "sexo": "F", "salvar": {"lote": "B4", "brinco": "117"}}]
import { spawn } from 'node:child_process'
import { mkdirSync, mkdtempSync, readFileSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

const [casosArq, saida, url = 'http://localhost:5000', chrome = 'google-chrome'] = process.argv.slice(2)
const casos = JSON.parse(readFileSync(casosArq, 'utf8'))
mkdirSync(saida, { recursive: true })
const PORTA = 9333
const espera = (ms) => new Promise((r) => setTimeout(r, ms))

const perfil = mkdtempSync(join(tmpdir(), 'chrome-teste-'))
const proc = spawn(chrome, ['--headless=new', `--remote-debugging-port=${PORTA}`, `--user-data-dir=${perfil}`,
  '--window-size=430,1000', '--no-first-run', '--no-default-browser-check', 'about:blank'], { stdio: 'ignore' })
process.on('exit', () => proc.kill()) // fecha o Chrome mesmo se algum passo falhar

let alvo
for (let i = 0; i < 50 && !alvo; i++) {
  await espera(200)
  try {
    const lista = await (await fetch(`http://127.0.0.1:${PORTA}/json/list`)).json()
    alvo = lista.find((t) => t.type === 'page')
  } catch { /* o Chrome ainda está abrindo */ }
}
if (!alvo) throw new Error('Chrome não abriu a porta de depuração')

const ws = new WebSocket(alvo.webSocketDebuggerUrl)
await new Promise((r) => ws.addEventListener('open', r))
let seq = 0
const pendentes = new Map()
ws.addEventListener('message', (ev) => {
  const m = JSON.parse(ev.data)
  if (m.id && pendentes.has(m.id)) {
    const { ok, erro } = pendentes.get(m.id)
    pendentes.delete(m.id)
    m.error ? erro(new Error(JSON.stringify(m.error))) : ok(m.result)
  }
})
const cdp = (method, params = {}) => new Promise((ok, erro) => {
  const id = ++seq
  pendentes.set(id, { ok, erro })
  ws.send(JSON.stringify({ id, method, params }))
})
const js = async (expr) => {
  const r = await cdp('Runtime.evaluate', { expression: expr, awaitPromise: true, returnByValue: true })
  return r.result.value
}
const ate = async (expr, ms = 120000) => {
  const t0 = Date.now()
  while (Date.now() - t0 < ms) {
    if (await js(`!!(${expr})`)) return true
    await espera(150)
  }
  return false
}
const captura = async (nome) => {
  const altura = await js('Math.ceil(document.documentElement.scrollHeight)')
  const r = await cdp('Page.captureScreenshot', { format: 'png', captureBeyondViewport: true,
    clip: { x: 0, y: 0, width: 430, height: altura, scale: 1 } })
  writeFileSync(join(saida, `${nome}.png`), Buffer.from(r.data, 'base64'))
  return `${nome}.png`
}
// define o valor de um input controlado pelo React e dispara o evento que ele escuta
const digitar = (sel, valor) => js(`(() => { const el = document.querySelector(${JSON.stringify(sel)});
  Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value').set.call(el, ${JSON.stringify(valor)});
  el.dispatchEvent(new Event('input', { bubbles: true })); return true })()`)
const texto = (sel) => js(`[...document.querySelectorAll(${JSON.stringify(sel)})].map((e) => e.innerText.trim())`)

await cdp('Page.enable')
await cdp('Runtime.enable')
await cdp('DOM.enable')
await cdp('Page.navigate', { url })
await ate("document.querySelector('input.file-input') !== null", 30000)

const resultados = []
for (const c of casos) {
  await js("document.getElementById('tab-estimar')?.click(); true")
  await ate("document.querySelector('input.file-input') !== null")
  const { root } = await cdp('DOM.getDocument', { depth: 1 })
  const { nodeId } = await cdp('DOM.querySelector', { nodeId: root.nodeId, selector: 'input.file-input' })
  await cdp('DOM.setFileInputFiles', { nodeId, files: [c.caminho] })
  await js(`document.querySelector('input[name=sexo][value="${c.sexo}"]').click(); true`)
  await ate("!document.querySelector('.btn-predict').disabled", 10000)
  const t0 = Date.now()
  await js("document.querySelector('.btn-predict').click(); true")
  await ate("document.querySelector('.btn-predict').getAttribute('aria-busy') === 'true'", 5000)
  await ate("document.querySelector('.btn-predict').getAttribute('aria-busy') !== 'true' && (document.querySelector('.card') || document.querySelector('.err'))")
  const tempo = Date.now() - t0
  await espera(1500) // o peso sobe animado por 750 ms; lê depois que a animação termina
  const r = {
    nome: c.nome, foto: c.caminho.split('/').pop(), sexo: c.sexo, tempo_ate_tela_ms: tempo,
    peso: (await texto('.readout'))[0] ?? null,
    arroba: (await texto('.readout-arroba'))[0] ?? null,
    margem: (await texto('.readout-margin'))[0] ?? null,
    faixa_tag: (await texto('.readout-label span:last-child'))[0] ?? null,
    avisos: await texto('.extrap'),
    erro: (await texto('.err'))[0] ?? null,
    imagens_evidencia: await js("document.querySelectorAll('.evidence img').length"),
  }
  if (c.salvar && r.peso) {
    await digitar('#animal-lote', c.salvar.lote)
    await digitar('#animal-brinco', c.salvar.brinco)
    await ate("!document.querySelector('.btn-save').disabled", 5000)
    await js("document.querySelector('.btn-save').click(); true")
    await ate("document.querySelector('.identify-saved') !== null", 10000)
    r.salvo = (await texto('.identify-saved'))[0] ?? null
  }
  r.captura = await captura(`resultado_${c.nome}`)
  resultados.push(r)
  console.log(JSON.stringify(r))
}

// histórico do rebanho e do animal
const historico = {}
await js("document.getElementById('tab-historico').click(); true")
await ate("document.querySelector('.history-view') !== null", 5000)
historico.aba = (await texto('#tab-historico'))[0]
historico.rebanho = await js(`[...document.querySelectorAll('.history-item')].map((e) => ({
  animal: e.querySelector('.history-animal')?.innerText, lote: e.querySelector('.history-lote')?.innerText,
  peso: e.querySelector('.history-peso')?.innerText, vezes: e.querySelector('.history-count')?.innerText ?? '1×' }))`)
historico.captura_rebanho = await captura('historico_rebanho')
await js(`(() => { const b = [...document.querySelectorAll('.history-item-btn')].find((e) => e.querySelector('.history-count')) ?? document.querySelector('.history-item-btn'); b?.click(); return true })()`)
await ate("document.querySelector('.animal-timeline') !== null", 5000)
historico.animal_titulo = (await texto('.history-view .head h1'))[0]
historico.animal_resumo = (await texto('.history-view .head p'))[0]
historico.animal_pesagens = await texto('.timeline-item .history-peso')
historico.captura_animal = await captura('historico_animal')
historico.localstorage = await js("JSON.parse(localStorage.getItem('peso-bovino-historico') || '[]').length")

// persistência: recarrega a página e confere o histórico
await cdp('Page.reload')
await ate("document.getElementById('tab-historico') !== null", 30000)
await js("document.getElementById('tab-historico').click(); true")
await ate("document.querySelector('.history-view') !== null", 5000)
historico.apos_recarregar = await js("document.querySelectorAll('.history-item').length")
console.log(JSON.stringify(historico))

writeFileSync(join(saida, 'interface.json'), JSON.stringify({ url, resultados, historico }, null, 1))
ws.close()
process.exit(0)
