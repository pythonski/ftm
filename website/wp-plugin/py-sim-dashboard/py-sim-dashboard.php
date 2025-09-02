<?php
/**
 * Plugin Name: Python Simulation Dashboard
 * Description: Shortcode [py_sim_dashboard] to interact with the Flask API.
 * Version: 0.1.1
 * Author: You
 */

if (!defined('ABSPATH')) { exit; }

function pysim_enqueue_assets() {
  wp_enqueue_script('plotly', 'https://cdn.plot.ly/plotly-latest.min.js', array(), '2.30.0', true);
  wp_enqueue_script('pysim-dashboard', plugins_url('pysim-dashboard.js', __FILE__), array('jquery', 'plotly'), '0.1.1', true);
}
add_action('wp_enqueue_scripts', 'pysim_enqueue_assets');

function pysim_shortcode_handler($atts) {
  $api_base = esc_url(get_option('pysim_api_base', 'http://localhost:8000'));
  ob_start();
  ?>
  <div id="pysim-dashboard" data-api="<?php echo $api_base; ?>">
    <div id="pysim-controls"></div>
    <button id="pysim-run">Run simulation</button>
    <pre id="pysim-status"></pre>
    <div id="pysim-plots" style="display:grid; grid-template-columns: repeat(2, minmax(280px, 1fr)); gap: 16px;">
      <div id="plot-gwp"></div>
      <div id="plot-training"></div>
      <div id="plot-automation"></div>
      <div id="plot-unemployment"></div>
    </div>
  </div>
  <?php
  return ob_get_clean();
}
add_shortcode('py_sim_dashboard', 'pysim_shortcode_handler'); 