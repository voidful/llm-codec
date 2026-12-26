(() => {
    'use strict';
    const tabs = [...document.querySelectorAll('.tab-btn')];
    const panels = [...document.querySelectorAll('.tab-panel')];
    const players = [...document.querySelectorAll('.audio-card audio')];

    let pending = 0;

    function pauseOthers(selected) {
        players.forEach(audio => {
            if (audio !== selected && !audio.paused) audio.pause();
        });
    }

    players.forEach(audio => {
        const group = audio.closest('.sample-group');
        const model = audio.closest('.audio-card').querySelector('.model-name').textContent;
        const sample = group.querySelector('.sample-group-title').textContent;
        audio.setAttribute('aria-label', sample + ', ' + model);
        audio.addEventListener('play', () => {
            if (audio.paused) return;
            if (group.closest('.tab-panel').hidden) audio.pause();
            else {
                pending++;
                pauseOthers(audio);
            }
        });
    });

    function selectTab(index, navigate = false) {
        if (!tabs[index].classList.contains('active')) {
            pending++;
            pauseOthers(null);
        }
        tabs.forEach((tab, i) => {
            const selected = i === index;
            tab.classList.toggle('active', selected);
            tab.setAttribute('aria-selected', String(selected));
            tab.tabIndex = selected ? 0 : -1;
            panels[i].classList.toggle('active', selected);
            panels[i].hidden = !selected;
        });
        if (navigate && location.hash !== '#' + panels[index].id) {
            history.pushState(null, '', '#' + panels[index].id);
        }
    }

    tabs.forEach((tab, i) => {
        tab.id = 'tab-' + tab.dataset.tab;
        tab.setAttribute('aria-controls', panels[i].id);
        panels[i].setAttribute('role', 'tabpanel');
        panels[i].setAttribute('aria-labelledby', tab.id);
        tab.addEventListener('click', () => selectTab(i, true));
        tab.addEventListener('keydown', event => {
            const keys = {
                ArrowLeft: (i + tabs.length - 1) % tabs.length,
                ArrowRight: (i + 1) % tabs.length,
                Home: 0,
                End: tabs.length - 1
            };
            if (!Object.hasOwn(keys, event.key)) return;
            event.preventDefault();
            selectTab(keys[event.key], true);
            tabs[keys[event.key]].focus();
        });
    });

    function followLink() {
        const target = document.getElementById(location.hash.slice(1));
        const panel = target?.closest('.tab-panel');
        if (panel) {
            selectTab(panels.indexOf(panel));
            const anchor = target === panel ? document.querySelector('.tab-nav') : target;
            anchor.scrollIntoView({block: 'start', behavior: 'instant'});
        } else if (!target || target.id === 'samples') {
            selectTab(0);
        }
    }

    function button(className, name) {
        const el = document.createElement('button');
        el.type = 'button';
        el.className = className;
        el.textContent = name;
        return el;
    }

    function setupComparison(group) {
        const grid = group.querySelector('.audio-grid');
        const tracks = [...grid.querySelectorAll('audio')];
        const names = [...grid.querySelectorAll('.model-name')].map(el => el.textContent.trim());
        const controls = document.createElement('div');
        controls.className = 'comparison';
        controls.setAttribute('role', 'group');
        controls.setAttribute('aria-label', group.querySelector('.sample-group-title').textContent);
        const transport = document.createElement('div');
        transport.className = 'compare-transport';
        const pause = button('compare-pause', 'Play');
        const reset = button('compare-reset', 'Reset');
        const timeline = document.createElement('input');
        timeline.type = 'range';
        timeline.min = 0;
        timeline.max = 4;
        timeline.step = 0.01;
        timeline.value = 0;
        timeline.setAttribute('aria-label', 'Position in seconds');
        const clock = document.createElement('span');
        clock.className = 'compare-clock';
        const info = document.createElement('div');
        info.setAttribute('role', 'status');
        info.className = 'compare-status';
        const choices = document.createElement('div');
        choices.className = 'compare-choices';
        let selected = 0;
        let starting = 0;
        const loaded = new Map();

        // A simple static server may not support byte-range requests. Make
        // only the selected four-second speech clip seekable in that case.
        async function seekableSource(audio) {
            if (location.protocol === 'file:' || audio.src.startsWith('blob:')) return;
            if (audio.seekable.length && audio.seekable.end(0) > 0) return;
            if (!loaded.has(audio)) {
                const download = fetch(audio.src).then(response => {
                    if (!response.ok) throw new Error('Missing sample');
                    return response.blob();
                });
                loaded.set(audio, download);
            }
            try {
                const blob = await loaded.get(audio);
                if (audio.paused && !audio.src.startsWith('blob:')) audio.src = URL.createObjectURL(blob);
            } finally {
                loaded.delete(audio);
            }
        }

        function position(seconds) {
            const duration = tracks[selected].duration || 4;
            timeline.max = duration;
            timeline.value = seconds;
            clock.textContent = seconds.toFixed(1) + ' / ' + duration.toFixed(1) + ' s';
            timeline.setAttribute('aria-valuetext', clock.textContent);
        }

        function describe(message) {
            info.textContent = message;
            pause.textContent = tracks[selected].paused ? 'Play' : 'Pause';
            [...choices.children].forEach((choice, index) => {
                choice.setAttribute('aria-pressed', String(index === selected));
            });
        }

        function error(index) {
            if (index !== selected) return;
            describe(names[index] + ' unavailable. Select it to retry or choose another model.');
        }

        async function play(index) {
            const current = tracks[selected];
            const seconds = current.ended ? 0 : (current.currentTime || Number(timeline.value));
            const next = tracks[index];
            const token = ++pending;
            pauseOthers(next);
            selected = index;
            starting = seconds;
            position(seconds);
            describe('Loading ' + names[index] + '…');
            try {
                await seekableSource(next);
                if (token !== pending || group.closest('.tab-panel').hidden) {
                    if (selected === index && next.paused) describe('Paused ' + names[index]);
                    return;
                }
                if (next.error) next.load();
                next.currentTime = starting;
                await next.play();
            } catch (reason) {
                if (token === pending && reason.name !== 'AbortError') error(index);
            }
        }

        tracks.forEach((audio, i) => {
            const choice = button('compare-choice', names[i]);
            choice.addEventListener('click', () => play(i));
            choices.append(choice);
            audio.addEventListener('loadedmetadata', () => {
                if (i === selected && starting > 0) audio.currentTime = Math.min(starting, audio.duration);
            });
            audio.addEventListener('play', () => {
                if (audio.paused) return;
                selected = i;
                describe('Playing ' + names[i]);
            });
            audio.addEventListener('timeupdate', () => {
                if (selected === i && audio.readyState >= 1) position(audio.currentTime);
            });
            audio.addEventListener('pause', () => {
                if (i === selected && audio.paused && !audio.error) {
                    describe((audio.ended ? 'Finished ' : 'Paused ') + names[i]);
                }
            });
            audio.addEventListener('error', () => error(i));
        });

        pause.addEventListener('click', () => {
            const current = tracks[selected];
            if (current.paused) play(selected);
            else current.pause();
        });
        reset.addEventListener('click', () => {
            pending++;
            starting = 0;
            tracks.forEach(audio => {
                audio.pause();
                audio.currentTime = 0;
            });
            position(0);
            describe('Ready · ' + names[selected]);
        });
        timeline.addEventListener('input', () => {
            starting = Number(timeline.value);
            tracks[selected].currentTime = starting;
            position(starting);
        });
        const details = document.createElement('details');
        const summary = document.createElement('summary');
        summary.textContent = 'Individual players';
        grid.before(controls, details);
        details.append(summary, grid);
        transport.append(pause, timeline, clock, reset);
        controls.append(choices, transport, info);
        position(0);
        describe('Ready · ' + names[0]);
    }

    document.querySelectorAll('#panel-speech .sample-group').forEach(setupComparison);
    document.querySelector('.listen-hint').hidden = false;
    selectTab(0);
    followLink();
    window.addEventListener('hashchange', followLink);
    window.addEventListener('popstate', followLink);
    window.addEventListener('pagehide', () => {
        pending++;
        pauseOthers(null);
    });
})();
