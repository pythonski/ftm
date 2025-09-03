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
    <div class="ftm-sim-container">
      <form id="ftm-sim-form">
        <label>Upload parameters JSON:
          <input type="file" name="file" id="ftm-sim-file" accept="application/json" required />
        </label>
        <button type="submit">Run simulation</button>
      </form>
      <div id="ftm-sim-status" style="margin-top:10px;"></div>
      <div id="ftm-sim-grid" style="display:grid;grid-template-columns:1fr 1fr;gap:16px;margin-top:16px;">
        <div class="ftm-card"><img id="img-gwp" style="max-width:100%;display:none;" /><div class="ftm-title">GWP</div></div>
        <div class="ftm-card"><img id="img-unemp" style="max-width:100%;display:none;" /><div class="ftm-title">Unemployment rate</div></div>
        <div class="ftm-card"><img id="img-ltr" style="max-width:100%;display:none;" /><div class="ftm-title">Largest training run</div></div>
        <div class="ftm-card"><img id="img-auto" style="max-width:100%;display:none;" /><div class="ftm-title">Automation levels</div></div>
      </div>
    </div>
    <?php
    return ob_get_clean();
  }
}

new FTM_Simulator_Plugin(); 