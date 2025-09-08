<?php
/**
 * Plugin Name: FTM Simulator
 * Description: Display a 2x2 grid of interactive Plotly charts from the combined_overlay_data.csv with a scenario dropdown (All, Plateau, Big AI, Race, Take-off).
 * Version: 2.0.0
 * Author: Your Name
 */

if (!defined('ABSPATH')) { exit; }

class FTM_Simulator_Plugin {
  const OPTION_API_ENDPOINT = 'ftm_sim_api_endpoint';

  public function __construct() {
    add_action('admin_menu', array($this, 'add_admin_menu'));
    add_action('admin_init', array($this, 'register_settings'));
    add_action('wp_enqueue_scripts', array($this, 'enqueue_assets'));
    add_shortcode('ftm_simulator', array($this, 'render_shortcode'));
  }

  public function add_admin_menu() {
    add_options_page('FTM Simulator', 'FTM Simulator', 'manage_options', 'ftm-simulator', array($this, 'render_settings_page'));
  }

  public function register_settings() {
    register_setting('ftm_simulator_settings', self::OPTION_API_ENDPOINT);
    add_settings_section('ftm_simulator_main', 'FTM Simulator Settings', function(){
      echo '<p>Optionally configure an API endpoint (not required for Plotly CSV view).</p>';
    }, 'ftm_simulator');
    add_settings_field(self::OPTION_API_ENDPOINT, 'API Endpoint', array($this, 'field_api_endpoint'), 'ftm_simulator', 'ftm_simulator_main');
  }

  public function field_api_endpoint() {
    $val = esc_url(get_option(self::OPTION_API_ENDPOINT, 'http://localhost:8000'));
    echo '<input type="text" name="' . esc_attr(self::OPTION_API_ENDPOINT) . '" value="' . $val . '" class="regular-text" />';
  }

  public function render_settings_page() {
    ?>
    <div class="wrap">
      <h1>FTM Simulator</h1>
      <form method="post" action="options.php">
        <?php settings_fields('ftm_simulator_settings'); ?>
        <?php do_settings_sections('ftm_simulator'); ?>
        <?php submit_button(); ?>
      </form>
    </div>
    <?php
  }

  public function enqueue_assets() {
    // Plotly.js
    wp_enqueue_script('plotly', 'https://cdn.plot.ly/plotly-2.27.0.min.js', array(), '2.27.0', true);

    // Our app
    wp_register_script('ftm-sim-app', plugins_url('js/app.js', __FILE__), array('plotly'), '2.0.0', true);

    // Load CSV contents from the repository path and expose to JS
    $csv_path = realpath(dirname(__FILE__) . '/../../ftm/overlay_plots/combined_overlay_data.csv');
    $csv_text = '';
    if ($csv_path && file_exists($csv_path)) {
      $csv_text = file_get_contents($csv_path);
    }

    // Load scenario defaults and JSONs
    $scenarios_dir = realpath(dirname(__FILE__) . '/../../ftm/scenarios/');
    $scenario_files = array(
      'plateau' => 'plateau.json',
      'big_ai' => 'baseline.json',
      'race' => 'race.json',
      'take_off' => 'aggro.json'
    );
    $scenario_defaults = array();
    $scenario_jsons = array();
    foreach ($scenario_files as $key => $file) {
      $p = $scenarios_dir ? $scenarios_dir . DIRECTORY_SEPARATOR . $file : '';
      $val = null;
      if ($p && file_exists($p)) {
        $content = file_get_contents($p);
        $json = json_decode($content, true);
        if (is_array($json)) {
          $scenario_jsons[$key] = $json;
          if (isset($json['full_automation_requirements_training'])) {
            $val = $json['full_automation_requirements_training'];
          }
        }
      }
      $scenario_defaults[$key] = $val;
    }

    wp_localize_script('ftm-sim-app', 'FTMSim', array(
      'csvText' => $csv_text,
      'scenarios' => array(
        array('value' => 'plateau', 'label' => 'Plateau'),
        array('value' => 'big_ai', 'label' => 'Big AI'),
        array('value' => 'race', 'label' => 'Race'),
        array('value' => 'take_off', 'label' => 'Take-off')
      ),
      'scenarioDefaults' => $scenario_defaults,
      'scenarioJsons' => $scenario_jsons,
      'apiEndpoint' => esc_url_raw(get_option(self::OPTION_API_ENDPOINT, 'http://localhost:8000'))
    ));
  }

  public function render_shortcode($atts) {
    wp_enqueue_script('ftm-sim-app');
    ob_start();
    ?>
    <style>
      .ftm-sim-container { max-width: 900px; }
      .ftm-sim-grid { display: grid; grid-template-columns: repeat(2, 1fr); gap: 12px; }
      .ftm-card { width: 100%; height: 320px; border: 1px solid #ddd; background: #fff; box-sizing: border-box; padding: 6px; }
      .ftm-title { margin: 0 0 6px 0; font-size: 14px; font-weight: 600; }
      .ftm-controls { margin: 12px 0; display: flex; align-items: center; gap: 12px; flex-wrap: wrap; }
      .ftm-select { padding: 6px 8px; }
      .ftm-sliders { margin-top: 14px; display: flex; flex-direction: column; gap: 10px; }
      .ftm-slider-row { display: grid; grid-template-columns: 220px 1fr 120px 180px 120px; align-items: center; gap: 10px; }
      .ftm-slider-row label { font-weight: 600; }
      input[type="range"].ftm-range { width: 100%; }
      details.ftm-details { border: 1px solid #ddd; padding: 4px 8px; background: #fff; }
      details.ftm-details > summary { cursor: pointer; list-style: none; }
      .ftm-menu { margin-top: 6px; display: grid; grid-template-columns: repeat(2, minmax(120px, 1fr)); gap: 6px 12px; }
      .ftm-upload { display: inline-flex; align-items: center; gap: 8px; }
      .ftm-name { width: 100%; max-width: 180px; }
      .ftm-run { white-space: nowrap; }
      @media (max-width: 760px) {
        .ftm-card { height: 280px; }
        .ftm-slider-row { grid-template-columns: 1fr; }
        .ftm-menu { grid-template-columns: 1fr; }
      }
    </style>
    <div class="ftm-sim-container">
      <div class="ftm-controls">
        <details id="ftm-scenario-details" class="ftm-details">
          <summary id="ftm-scenario-summary">Select scenarios</summary>
          <div id="ftm-scenario-options" class="ftm-menu"></div>
        </details>
        <div class="ftm-upload">
          <label for="ftm-upload-json">Add scenario JSON:</label>
          <input type="file" id="ftm-upload-json" accept="application/json" />
          <button id="ftm-upload-btn" type="button">Add</button>
        </div>
        <div id="ftm-sim-status" style="font-size:12px;"></div>
      </div>
      <div id="ftm-sim-grid" class="ftm-sim-grid">
        <div class="ftm-card">
          <div class="ftm-title">GWP</div>
          <div id="plot-gwp" style="width:100%;height:calc(100% - 24px);"></div>
        </div>
        <div class="ftm-card">
          <div class="ftm-title">Unemployment rate</div>
          <div id="plot-unemp" style="width:100%;height:calc(100% - 24px);"></div>
        </div>
        <div class="ftm-card">
          <div class="ftm-title">Largest training run</div>
          <div id="plot-ltr" style="width:100%;height:calc(100% - 24px);"></div>
        </div>
        <div class="ftm-card">
          <div class="ftm-title">Automation levels</div>
          <div id="plot-auto" style="width:100%;height:calc(100% - 24px);"></div>
        </div>
      </div>
      <div id="ftm-sliders" class="ftm-sliders"></div>
    </div>
    <?php
    return ob_get_clean();
  }
}

new FTM_Simulator_Plugin(); 