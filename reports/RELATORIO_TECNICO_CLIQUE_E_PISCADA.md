# Relatório Técnico — Efetividade de Clique e Detecção Diferencial de Piscada (v0.3.11)

**Data:** 2026-12-30  
**Branch:** `feat/action-review`  
**Escopo Crítico (`AGENTS.md` §6):** `lorena/domain/models.py`, `lorena/config.py`, `lorena/vision/gaze_features.py`, `lorena/vision/blink_detector.py`, `lorena/services/cursor_session.py`, `settings/config.json`.

---

## 1. Diagnóstico das Causas-Raiz

Foi executado um diagnóstico guiado em 4 fases (`rest`, `left_center`, `left_down`, `both`) capturando **1.069 quadros reais** (45,0 s) com o perfil ativo (`open_ear.left = 0.2772`, `open_ear.right = 0.2590`) comparando EAR bruto, `OpennessModel` e *blendshapes* do MediaPipe (`eyeBlinkLeft` / `eyeBlinkRight`).

1. **Inversão de lateralidade descartada:**
   - Correlação `(-EAR_L vs eyeBlinkLeft) = 0.99` (e `0.88` contra `eyeBlinkRight`), confirmando mapeamento anatômico correto.
2. **Causa-Raiz A — Saturação pelo piso morto `closed_ratio = 0.35` olhando para baixo (`0/4` acertos em `left_down`):**
   - `OpennessModel.openness()` definia `closed = open_ear * 0.35` (`~0.091` no olho direito), saturando em `0.00` qualquer `EAR <= 0.091`.
   - Nos 4 winks do olho esquerdo olhando para baixo (`left_down`), o olho esquerdo fechou em `EAR_L = 0.054–0.060` enquanto o direito (aberto, porém com pálpebra abaixada pelo olhar vertical) ficou em `EAR_R = 0.087–0.092` — **1,66× a 1,72× maior**. Como ambos zeraram em `openness = 0.00`, o `BlinkDetector` converteu todos os 4 eventos para `BOTH` e cancelou os cliques.
3. **Causa-Raiz B — Período refratário excessivo (`refractory_s = 0.40 s`) engolindo cliques consecutivos (`3/13` perdidos em `left_center`):**
   - Tentativas rápidas de clique (`+220 ms` a `+380 ms` após o clique anterior) ocorreram enquanto o detector ainda estava retido em `REFRACTORY`, descartando silenciosamente os 3 winks válidos.
4. **Custo de `output_face_blendshapes=True`:**
   - Ativar blendshapes elevou a inferência para mediana `22.67 ms` (p95 `30.25 ms`), derrubando a taxa para `24.6 FPS` (abaixo do SLA crítico de `≥ 25 FPS` e meta `≥ 30 FPS`).

---

## 2. Fundamentação Matemática e Biomecânica

Seja $r_i = \frac{\text{EAR}_i}{\text{base}_i}$ a razão contínua de abertura sem piso morto (`OpennessModel.normalized_ear`), preservada mesmo quando ambos os olhos atingem `openness == 0.0`.

Ao olhar para baixo ou inclinar a cabeça (*pitch*), ambas as pálpebras sofrem redução aproximadamente multiplicativa por um fator comum $k(v, \text{pitch}) \in (0, 1]$:

$$r_{\text{clique}}' \approx k \cdot r_{\text{clique}}, \qquad r_{\text{outro}}' \approx k \cdot r_{\text{outro}}$$

A **razão de assimetria diferencial**:

$$\mathcal{R} = \frac{r_{\text{outro}}}{\max(r_{\text{clique}},\, \epsilon)}, \qquad \epsilon = 0.05$$

cancela analiticamente o fator comum $k(v, \text{pitch})$:

- **Winks unilaterais no centro (`13` episódios):** $\mathcal{R} \in [1.88,\, 2.20]$
- **Winks unilaterais olhando para baixo (`4` episódios):** $\mathcal{R} \in [1.66,\, 1.72]$
- **Piscadas bilaterais naturais (`5` episódios):** $\mathcal{R} \in [0.91,\, 1.13]$

Com limiar `asymmetry_ratio = 1.35`, existe **margem de separação livre de sobreposição** tanto acima (`1.35 → 1.66`) quanto abaixo (`1.13 → 1.35`).

Complementos na máquina de estados (`BlinkDetector`):
- **Histerese sem saturação:** `ear_close_ratio = 0.45`, `ear_reopen_ratio = 0.60`.
- **Confirmação temporal de `BOTH`:** exige `both_confirm_frames = 3` quadros consecutivos com `other_closed` e $\mathcal{R} < 1.35$ antes de rebaixar `WINK → BOTH`, tornando o clique imune a sincinesia transitória de 1–2 frames.
- **Responsividade:** `min_wink_s = 0.15 s` e `refractory_s = 0.15 s` (suporta cliques consecutivos a partir de ~200 ms sem re-disparo no mesmo gesto).

---

## 3. Métricas Comparativas Empíricas (*Antes vs. Depois*)

Simulação offline sobre os mesmos **1.069 quadros reais** coletados no diagnóstico guiado:

| Detector | `rest` (FP) | `left_center` | `left_down` | `both` (FP) | Overhead Extra / Frame | FPS Médio |
|---|---|---|---|---|---|---|
| **Antes:** `Openness` clipado + `refractory=0.40s` | 0 | 10 / 13 (77%) | 0 / 4 (0%) | 0 | 0,00 ms | ~30 FPS |
| **Alternativa descartada:** Blendshapes + Assimetria | 0 | 10 / 13 (77%) | 2 / 4 (50%) | 0 | ~22,67 ms (med.) | 24,6 FPS |
| **Depois (v0.3.11):** `EAR_norm` + $\mathcal{R} \ge 1.35$ + debounce 3f + `refractory=0.15s` | **0** | **13 / 13 (100%)** | **4 / 4 (100%)** | **0** | **0,00 ms** | **~30 FPS** |

- **Suíte automatizada:** `78/78` testes aprovados em **`8.37s`** (`pytest -q`, zero falhas, zero skips).

---

## 4. Implicações Arquiteturais e Contratos

- **`GazeFeatures` (`lorena/domain/models.py`):** novos campos opcionais `ear_norm_left: float | None = None` e `ear_norm_right: float | None = None` preservam 100% de compatibilidade com instâncias e testes legados.
- **`BlinkDetector` (`lorena/vision/blink_detector.py`):** novos parâmetros keyword-only em `update(..., *, ear_norm_left=None, ear_norm_right=None)` com fallback automático para `openness` caso omitidos. FSM fatorada em `_select_signal`, `_handle_open`, `_handle_wink`, `_handle_both` e `_handle_refractory`.
- **`GazeFeatureExtractor` (`lorena/vision/gaze_features.py`):** preenche `ear_norm_left`/`ear_norm_right` em **todos** os retornos, inclusive no caminho antecipado `acc_o <= 1e-6`.
- **`BlinkSettings` (`lorena/config.py`) e `settings/config.json`:** sincronizados com os novos parâmetros calibrados (`ear_close_ratio=0.45`, `ear_reopen_ratio=0.60`, `asymmetry_ratio=1.35`, `both_confirm_frames=3`, `asymmetry_floor=0.05`, `min_wink_s=0.15`, `refractory_s=0.15`).
- **Isolamento de testes de UI:** `tests/conftest.py` passou a isolar `CONFIG_FILE` via fixture `autouse`; `tests/test_camera_preview.py` e `tests/test_ui_main_window.py` passaram a usar `tk_root` e mock de `CameraPreview._worker` / `list_available_cameras`, eliminando vazamento de threads MSMF e falhas intermitentes de Tcl/Tk (tempo total reduzido para `8.37s`).
