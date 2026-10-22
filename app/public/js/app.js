(function () {
  function wireSubmitLoader(selector, loadingText) {
    var form = document.querySelector(selector);
    if (!form) return;
    var btn = form.querySelector('button[type="submit"]');
    if (!btn) return;

    form.addEventListener('submit', function () {
      form.classList.add('is-loading');
      btn.disabled = true;
      btn.dataset.originalText = btn.textContent;
      btn.textContent = loadingText;
      btn.classList.add('loading');
    });
  }

  function wireDrawer() {
    var drawer = document.getElementById('app_drawer');
    var openBtn = document.getElementById('drawer_toggle');
    var closeBtn = document.getElementById('drawer_close');
    var backdrop = document.getElementById('drawer_backdrop');
    if (!drawer || !openBtn || !closeBtn || !backdrop) return;

    function openDrawer() {
      drawer.classList.add('open');
      drawer.setAttribute('aria-hidden', 'false');
      openBtn.setAttribute('aria-expanded', 'true');
      backdrop.hidden = false;
      document.body.classList.add('is-drawer-open');
      closeBtn.focus();
    }

    function closeDrawer() {
      drawer.classList.remove('open');
      drawer.setAttribute('aria-hidden', 'true');
      openBtn.setAttribute('aria-expanded', 'false');
      backdrop.hidden = true;
      document.body.classList.remove('is-drawer-open');
      openBtn.focus();
    }

    openBtn.addEventListener('click', openDrawer);
    closeBtn.addEventListener('click', closeDrawer);
    backdrop.addEventListener('click', closeDrawer);

    document.addEventListener('keydown', function (event) {
      if (event.key === 'Escape' && drawer.classList.contains('open')) {
        closeDrawer();
      }
    });

    var links = drawer.querySelectorAll('a');
    links.forEach(function (link) {
      link.addEventListener('click', closeDrawer);
    });
  }

  function wireNewGamePlayers() {
    var form = document.getElementById('new_game_form');
    if (!form) return;

    var titleInput = document.getElementById('game_title');
    var randomTitleBtn = document.getElementById('random_title_btn');
    var list = document.getElementById('participants_list');
    var addBtn = document.getElementById('add_participant_btn');
    var hiddenPlayers = document.getElementById('players_hidden');
    var counter = document.getElementById('participants_counter');
    var roundsCounter = document.getElementById('rounds_counter');
    var errorBox = document.getElementById('participants_error');
    var confirmDialog = document.getElementById('new_game_confirm_dialog');
    var confirmSummary = document.getElementById('new_game_confirm_summary');
    var cancelConfirmBtn = document.getElementById('new_game_cancel_btn');
    var confirmCreateBtn = document.getElementById('new_game_confirm_btn');
    if (!list || !addBtn || !hiddenPlayers || !counter || !errorBox) return;

    var minPlayers = 2;
    var maxPlayers = 10;
    var titlePrefixes = [
      'Noche',
      'Mesa',
      'Duelo',
      'Fiesta',
      'Torneo',
      'Ronda',
      'Liga',
      'Club'
    ];
    var titleMoods = [
      'de los comodines',
      'sin piedad',
      'con risas',
      'del as bajo la manga',
      'a todo ritmo',
      'de cartas locas',
      'con final feliz',
      'de pura suerte'
    ];

    function randomItem(items) {
      return items[Math.floor(Math.random() * items.length)];
    }

    function localRandomGameTitle() {
      return randomItem(titlePrefixes) + ' ' + randomItem(titleMoods);
    }

    if (titleInput && randomTitleBtn) {
      function applyRandomTitle(title) {
        titleInput.value = title;
        titleInput.focus();
      }

      function finishRandomTitle(previousText) {
        randomTitleBtn.disabled = false;
        randomTitleBtn.textContent = previousText;
      }

      randomTitleBtn.addEventListener('click', function () {
        var previousText = randomTitleBtn.textContent;
        randomTitleBtn.disabled = true;
        randomTitleBtn.textContent = '...';

        fetch('/api/random-game-title', { headers: { Accept: 'application/json' } })
          .then(function (response) {
            if (!response.ok) throw new Error('No API title');
            return response.json();
          })
          .then(function (data) {
            applyRandomTitle(data.title || localRandomGameTitle());
          })
          .catch(function () {
            applyRandomTitle(localRandomGameTitle());
          })
          .then(function () {
            finishRandomTitle(previousText);
          });
      });
    }

    function participantInputs() {
      return Array.prototype.slice.call(list.querySelectorAll('input[data-participant-name="1"]'));
    }

    function updateRowLabels() {
      participantInputs().forEach(function (input, index) {
        input.placeholder = 'Participante ' + (index + 1);
        input.setAttribute('aria-label', 'Participante ' + (index + 1));
      });
    }

    function normalizedNames() {
      return participantInputs().map(function (input) {
        return input.value.trim();
      }).filter(function (name) {
        return name.length > 0;
      });
    }

    function fieldValue(selector, fallback) {
      var field = form.querySelector(selector);
      return field ? field.value : fallback;
    }

    function selectedRoundNames() {
      return Array.prototype.slice.call(form.querySelectorAll('input[name="rounds[]"]:checked')).map(function (input) {
        return input.value;
      });
    }

    function selectedModeText() {
      var checked = form.querySelector('input[name="mode"]:checked');
      if (!checked) return 'Invitado';
      return checked.value === 'registered' ? 'Usuario registrado' : 'Invitado';
    }

    function monkeyModeText() {
      return fieldValue('select[name="monkey_mode"]', 'value') === '10' ? 'Monos valen 10' : 'Monos valen su valor';
    }

    function addSummaryItem(label, value) {
      var item = document.createElement('div');
      var labelEl = document.createElement('span');
      var valueEl = document.createElement('span');

      item.className = 'summary-item';
      labelEl.className = 'summary-label';
      valueEl.className = 'summary-value';
      labelEl.textContent = label;
      valueEl.textContent = value;

      item.appendChild(labelEl);
      item.appendChild(valueEl);
      confirmSummary.appendChild(item);
    }

    function renderConfirmSummary(names, rounds) {
      var title = titleInput && titleInput.value.trim() ? titleInput.value.trim() : 'Partida Carioca';
      var listedNames = names.slice(0, 5).join(', ');
      if (names.length > 5) listedNames += ' +' + (names.length - 5) + ' más';

      confirmSummary.textContent = '';
      addSummaryItem('Nombre', title);
      addSummaryItem('Jugadores', names.length + ': ' + listedNames);
      addSummaryItem('Modo', selectedModeText());
      addSummaryItem('Primera ronda', rounds[0]);
      addSummaryItem('Rondas', rounds.length + ' seleccionadas');
      addSummaryItem('Reglas', 'As ' + fieldValue('input[name="ace_points"]', '20') + ', Joker ' + fieldValue('input[name="joker_points"]', '50') + ', ' + monkeyModeText());
    }

    function openConfirmDialog(names, rounds) {
      renderConfirmSummary(names, rounds);

      if (confirmDialog && typeof confirmDialog.showModal === 'function') {
        confirmDialog.showModal();
        confirmCreateBtn.focus();
        return;
      }

      if (window.confirm('Crear partida y comenzar la primera ronda?')) {
        submitConfirmedForm();
      }
    }

    function submitConfirmedForm() {
      form.dataset.confirmed = '1';
      if (typeof form.requestSubmit === 'function') {
        form.requestSubmit();
      } else {
        form.submit();
      }
    }

    function refreshState() {
      var rows = list.querySelectorAll('.participant-row');
      var count = rows.length;
      counter.textContent = count + '/10 participantes';
      addBtn.disabled = count >= maxPlayers;

      rows.forEach(function (row) {
        var removeBtn = row.querySelector('button[data-remove-participant="1"]');
        if (!removeBtn) return;
        removeBtn.disabled = count <= minPlayers;
      });
      updateRowLabels();
    }

    function refreshRoundsCounter() {
      if (!roundsCounter) return;
      var count = selectedRoundNames().length;
      roundsCounter.textContent = count === 1 ? '1 ronda seleccionada' : count + ' rondas seleccionadas';
    }

    function clearError() {
      errorBox.style.display = 'none';
      errorBox.textContent = '';
    }

    function setError(message) {
      errorBox.textContent = message;
      errorBox.style.display = 'block';
    }

    function addRow(defaultName) {
      var count = list.querySelectorAll('.participant-row').length;
      if (count >= maxPlayers) return;

      var row = document.createElement('div');
      row.className = 'participant-row';

      var input = document.createElement('input');
      input.type = 'text';
      input.setAttribute('data-participant-name', '1');
      input.value = defaultName || '';

      var removeBtn = document.createElement('button');
      removeBtn.type = 'button';
      removeBtn.className = 'btn tertiary';
      removeBtn.setAttribute('data-remove-participant', '1');
      removeBtn.textContent = 'Quitar';
      removeBtn.addEventListener('click', function () {
        if (list.querySelectorAll('.participant-row').length <= minPlayers) return;
        row.remove();
        refreshState();
      });

      row.appendChild(input);
      row.appendChild(removeBtn);
      list.appendChild(row);
      refreshState();
    }

    addBtn.addEventListener('click', function () {
      addRow('');
      clearError();
    });

    form.querySelectorAll('input[name="rounds[]"]').forEach(function (input) {
      input.addEventListener('change', refreshRoundsCounter);
    });

    form.addEventListener('submit', function (event) {
      var names = normalizedNames();
      var rounds = selectedRoundNames();
      if (names.length < minPlayers) {
        event.preventDefault();
        setError('Debes ingresar al menos 2 participantes con nombre.');
        return;
      }
      if (names.length > maxPlayers) {
        event.preventDefault();
        setError('Se permiten como máximo 10 participantes.');
        return;
      }
      if (rounds.length === 0) {
        event.preventDefault();
        setError('Debes elegir al menos una ronda.');
        return;
      }
      clearError();
      hiddenPlayers.value = names.join(', ');

      if (form.dataset.confirmed === '1') return;

      event.preventDefault();
      openConfirmDialog(names, rounds);
    });

    if (confirmDialog && cancelConfirmBtn && confirmCreateBtn) {
      cancelConfirmBtn.addEventListener('click', function () {
        confirmDialog.close();
      });

      confirmCreateBtn.addEventListener('click', function () {
        confirmDialog.close();
        submitConfirmedForm();
      });
    }

    addRow('');
    addRow('');
    refreshState();
    refreshRoundsCounter();

    // ── Player presets ──────────────────────────────────────────────────────
    var presetLoader  = document.getElementById('preset_loader');
    var presetSelect  = document.getElementById('preset_select');
    var presetLoadBtn = document.getElementById('preset_load_btn');
    var presetSaveBtn = document.getElementById('preset_save_btn');
    var presetNameInput = document.getElementById('preset_name_input');
    var presetSaveStatus = document.getElementById('preset_save_status');

    if (presetLoader && presetSelect) {
      fetch('/player_presets', { headers: { Accept: 'application/json' } })
        .then(function (r) { return r.json(); })
        .then(function (presets) {
          if (!presets.length) return;
          presets.forEach(function (p) {
            var opt = document.createElement('option');
            opt.value = JSON.stringify(p.players);
            opt.textContent = p.name + ' (' + p.players.join(', ') + ')';
            presetSelect.appendChild(opt);
          });
          presetLoader.style.display = '';
        })
        .catch(function () {});

      // Check for ?preset=id in URL (coming from dashboard "Usar" link)
      var urlPresetId = new URLSearchParams(location.search).get('preset');
      if (urlPresetId) {
        fetch('/player_presets', { headers: { Accept: 'application/json' } })
          .then(function (r) { return r.json(); })
          .then(function (presets) {
            var found = presets.find(function (p) { return String(p.id) === urlPresetId; });
            if (!found) return;
            loadPresetPlayers(found.players);
            presetLoader.style.display = '';
          })
          .catch(function () {});
      }
    }

    function loadPresetPlayers(players) {
      while (list.querySelectorAll('.participant-row').length > 0) {
        var first = list.querySelector('.participant-row');
        if (first) first.remove();
      }
      players.forEach(function (name) { addRow(name); });
      while (list.querySelectorAll('.participant-row').length < 2) { addRow(''); }
      refreshState();
    }

    if (presetLoadBtn && presetSelect) {
      presetLoadBtn.addEventListener('click', function () {
        if (!presetSelect.value) return;
        var players = JSON.parse(presetSelect.value);
        loadPresetPlayers(players);
      });
    }

    if (presetSaveBtn && presetNameInput) {
      presetSaveBtn.addEventListener('click', function () {
        var name = presetNameInput.value.trim();
        var players = normalizedNames();
        if (!name) { presetNameInput.focus(); return; }
        if (players.length < 2) return;
        presetSaveBtn.disabled = true;
        fetch('/player_presets', {
          method: 'POST',
          headers: { 'Content-Type': 'application/x-www-form-urlencoded' },
          body: 'name=' + encodeURIComponent(name) + '&players_json=' + encodeURIComponent(JSON.stringify(players))
        })
          .then(function (r) { return r.json(); })
          .then(function (data) {
            if (data.ok) {
              presetSaveStatus.textContent = '✓ Grupo "' + name + '" guardado.';
              presetSaveStatus.style.display = 'block';
              presetNameInput.value = '';
            }
          })
          .catch(function () {
            presetSaveStatus.textContent = 'Error al guardar.';
            presetSaveStatus.style.display = 'block';
          })
          .finally(function () { presetSaveBtn.disabled = false; });
      });
    }
  }

  function init() {
    wireSubmitLoader('form[action$="/rounds/player/confirm_cards"]', 'Procesando...');
    wireDrawer();
    wireNewGamePlayers();
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
  } else {
    init();
  }
})();

// ── Preset delete (dashboard) ─────────────────────────────────────────────────
(function () {
  document.addEventListener('click', function (e) {
    var btn = e.target.closest('[data-delete-preset]');
    if (!btn) return;
    var id = btn.dataset.deletePreset;
    var name = btn.dataset.presetName || 'este grupo';
    if (!confirm('¿Eliminar el grupo "' + name + '"?')) return;
    fetch('/player_presets/' + id, { method: 'DELETE' })
      .then(function (r) { return r.json(); })
      .then(function (d) { if (d.ok) btn.closest('.preset-item').remove(); })
      .catch(function () {});
  });
})();

// ── Ajax navigation (smooth in-game transitions) ─────────────────────────────
(function () {
  var main = null;

  function getMain() {
    return main || (main = document.getElementById('page-content'));
  }

  function reExecScripts(container) {
    Array.from(container.querySelectorAll('script')).forEach(function (old) {
      var s = document.createElement('script');
      Array.from(old.attributes).forEach(function (a) { s.setAttribute(a.name, a.value); });
      s.textContent = old.textContent;
      old.parentNode.replaceChild(s, old);
    });
  }

  function swapPage(html, url) {
    if (typeof window._scannerStop === 'function') { window._scannerStop(); window._scannerStop = null; }
    var doc = new DOMParser().parseFromString(html, 'text/html');
    var newMain = doc.getElementById('page-content');
    var cur = getMain();
    if (!newMain || !cur) return;
    cur.innerHTML = newMain.innerHTML;
    history.pushState(null, doc.title || '', url);
    document.title = doc.title || document.title;
    reExecScripts(cur);
    cur.classList.remove('is-navigating');
    window.scrollTo(0, 0);
  }

  window._swapPage = swapPage;

  async function ajaxSubmit(form) {
    var cur = getMain();
    if (cur) cur.classList.add('is-navigating');
    try {
      var res = await fetch(form.action || location.href, {
        method: (form.method || 'POST').toUpperCase(),
        body: new FormData(form)
      });
      swapPage(await res.text(), res.url);
    } catch (_) {
      if (cur) cur.classList.remove('is-navigating');
      form.submit();
    }
  }

  document.addEventListener('submit', function (e) {
    if (!e.target.hasAttribute('data-ajax')) return;
    e.preventDefault();
    ajaxSubmit(e.target);
  });

  window.addEventListener('popstate', function () {
    var cur = getMain();
    if (cur) cur.classList.add('is-navigating');
    fetch(location.href)
      .then(function (r) { return r.text(); })
      .then(function (html) { swapPage(html, location.href); })
      .catch(function () { location.reload(); });
  });
})();
