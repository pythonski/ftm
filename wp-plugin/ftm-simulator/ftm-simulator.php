<?php
/**
 * Plugin Name: FTM Simulator
 * Description: Upload a JSON to run the dockerized FTM model via Flask API and display 2x2 grid of PNG outputs.
 * Version: 1.0.0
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
      echo '<p>Configure the Flask API endpoint that runs the model.</p>';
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
    wp_register_script('ftm-sim-app', plugins_url('js/app.js', __FILE__), array('jquery'), '1.0.0', true);
    wp_localize_script('ftm-sim-app', 'FTMSim', array(
      'apiEndpoint' => esc_url_raw(get_option(self::OPTION_API_ENDPOINT, 'http://localhost:8000')),
      'nonce' => wp_create_nonce('ftm-sim-nonce')
    ));
  }

  public function render_shortcode($atts) {
    wp_enqueue_script('ftm-sim-app');
    ob_start();
    ?>
    <style>
      .ftm-sim-container { max-width: 760px; margin: 0 auto; width: 100%; clear: both; }
      .ftm-sim-container .ftm-sim-grid { display: grid; grid-template-columns: repeat(2, 360px); gap: 8px; }
      .ftm-sim-container .ftm-card { width: 360px; height: 240px; border: 1px solid #ddd; background: #fafafa; padding: 6px; box-sizing: border-box; }
      .ftm-sim-container .ftm-card img { width: 100%; height: 100%; object-fit: contain; display: none; background: #fff; }
      .ftm-sim-container .ftm-title { margin-top: 4px; font-size: 12px; text-align: center; }
      .ftm-sim-container .ftm-controls { margin-top: 12px; display: flex; align-items: center; gap: 12px; }
      .ftm-sim-container #ftm-sim-status { font-size: 12px; }
      @media (max-width: 760px) {
        .ftm-sim-container .ftm-sim-grid { grid-template-columns: 1fr; }
        .ftm-sim-container .ftm-card { width: 100%; height: 220px; }
      }
    </style>
    <div class="ftm-sim-container">
      <div id="ftm-sim-grid" class="ftm-sim-grid">
        <div class="ftm-card"><img id="img-gwp" /><div class="ftm-title">GWP</div></div>
        <div class="ftm-card"><img id="img-unemp" /><div class="ftm-title">Unemployment rate</div></div>
        <div class="ftm-card"><img id="img-ltr" /><div class="ftm-title">Largest training run</div></div>
        <div class="ftm-card"><img id="img-auto" /><div class="ftm-title">Automation levels</div></div>
      </div>
      <div class="ftm-controls">
        <form id="ftm-sim-form">
          <label>Upload parameters JSON:
            <input type="file" name="file" id="ftm-sim-file" accept="application/json" required />
          </label>
          <button type="submit">Run simulation</button>
        </form>
        <div id="ftm-sim-status"></div>
      </div>
    </div>
    <?php
    return ob_get_clean();
  }
}

new FTM_Simulator_Plugin(); 